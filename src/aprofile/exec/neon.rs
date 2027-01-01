//! AArch32 Advanced SIMD. Arm DDI 0406C A7.4, A7.7, A7.8, A8.8 and
//! B1.11.1, with the Armv8 additions of DDI 0487 F6.1 (`VRINT*`,
//! `VCVT{A,N,P,M}`, `VMAXNM`, `VMINNM`). A32 and T32 use different
//! prefixes and positions for U. They agree on the remaining 24 bits.
//! The Cryptographic Extension (DDI 0487 F6.1: `AES*`, `SHA1*`, `SHA256*`,
//! `VMULL.P64`) executes only on a core built with it, and shares its
//! arithmetic with the A64 core. Half-precision arithmetic is absent.
//!
//! A Q operand names an even/odd pair of VFP D registers. Operations
//! spanning halves read their inputs before writing either register.
//! The other operations act on each D independently.
//!
//! Floating-point lanes use the standard FPSCR value and accumulate
//! their exceptions in `FPSCR`. Saturation sets `FPSCR.QC`.

use super::super::vfp::{self, VfpRegs, fpscr};
use super::fpops::{self as fp, Compare};
use super::{AccessKind, Ex, Exec, psr};
use crate::simd_int::{self as lane, SatTo};
use rsemu_core::value::{Endian, Width};
use rsemu_float::{B32, Flags, Round};

/// The Cryptographic Extension's instructions. All operate on whole Q
/// registers, except that `Pmull64` reads two D registers.
#[derive(Clone, Copy)]
enum Crypto {
    Aese,
    Aesd,
    Aesmc,
    Aesimc,
    Sha1c,
    Sha1p,
    Sha1m,
    Sha1h,
    Sha1su0,
    Sha1su1,
    Sha256h,
    Sha256h2,
    Sha256su0,
    Sha256su1,
    Pmull64,
}

enum Operation {
    Crypto {
        op: Crypto,
        n: u8,
        m: u8,
    },
    Float {
        op: Float,
        n: u8,
        m: u8,
        scalar: Option<u32>,
    },
    FloatPair {
        op: Float,
        n: u8,
        m: u8,
    },
    FloatUnary {
        op: FloatUnary,
        m: u8,
    },
    Shift {
        op: Shift,
        m: u8,
        size: u32,
        amount: u32,
    },
    Long {
        op: Long,
        n: u8,
        m: u8,
        size: u32,
        unsigned: bool,
        scalar: Option<u32>,
    },
    Wide {
        n: u8,
        m: u8,
        size: u32,
        unsigned: bool,
        subtract: bool,
    },
    High {
        n: u8,
        m: u8,
        size: u32,
        round: bool,
        subtract: bool,
    },
    Unary {
        op: Unary,
        m: u8,
        size: u32,
    },
    PairLong {
        m: u8,
        size: u32,
        unsigned: bool,
        accumulate: bool,
    },
    Half {
        m: u8,
        widen: bool,
    },
    Permute {
        op: Permutation,
        m: u8,
        size: u32,
    },
    Widen {
        m: u8,
        size: u32,
        shift: u32,
        signed: bool,
    },
    Narrow {
        m: u8,
        size: u32,
        shift: u32,
        signed: bool,
        round: bool,
        to: SatTo,
    },
    Reverse {
        m: u8,
        size: u32,
        group: u32,
    },
    Broadcast {
        m: u8,
        size: u32,
        index: u32,
    },
    Table {
        n: u8,
        m: u8,
        len: u8,
        keep: bool,
    },
    Extract {
        n: u8,
        m: u8,
        offset: u32,
    },
    Duplicate {
        rt: u8,
        size: u32,
    },
    Scalar {
        rt: u8,
        size: u32,
        index: u32,
        to_core: bool,
        unsigned: bool,
    },
    Register {
        op: Binary,
        n: u8,
        m: u8,
        size: u32,
        scalar: Option<u32>,
    },
    Immediate {
        op: Immediate,
        value: u64,
    },
    Memory(Memory),
}

struct Vector {
    d: u8,
    regs: u8,
    operation: Operation,
}

enum Permutation {
    Swap,
    Transpose,
    Unzip,
    Zip,
}

impl Permutation {
    /// DDI 0406C A8.8.418, .420, .422 and .423. Treat a pair of D or
    /// Q registers as one sequence of lanes. VTRN exchanges adjacent
    /// odd and even lanes across registers. VZIP interleaves the two
    /// inputs, and VUZP takes alternating elements of the sequence.
    fn apply(self, input: [u128; 2], size: u32, regs: u8) -> [u128; 2] {
        let n = (8 * u32::from(regs)) >> size;
        let mut out = [0; 2];
        for i in 0..2 * n {
            let src = match self {
                Self::Swap => i ^ n,
                Self::Transpose => (i & 1) * n + ((i % n) & !1) + i / n,
                Self::Unzip => 2 * (i % n) + i / n,
                Self::Zip => (i & 1) * n + i / 2,
            };
            let value = lane::elem(input[(src / n) as usize], size, src % n);
            let dest = &mut out[(i / n) as usize];
            *dest = lane::set_elem(*dest, size, i % n, value);
        }
        out
    }
}

pub(in crate::aprofile) enum Immediate {
    Move,
    Or,
    Clear,
}

#[derive(Clone, Copy)]
pub(in crate::aprofile) enum Logic {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Bsl,
    Bit,
    Bif,
}

#[derive(Clone, Copy)]
pub(in crate::aprofile) enum Packed {
    Add,
    Sub,
    Eq,
    Test,
    Sge,
    Sgt,
    Uge,
    Ugt,
    Smax,
    Smin,
    Umax,
    Umin,
}

#[derive(Clone, Copy)]
enum Binary {
    Logical(Logic),
    Integer(Packed),
    Mul,
    Mla,
    Mls,
    PolyMul,
    Halve {
        unsigned: bool,
        round: bool,
        subtract: bool,
    },
    QAdd {
        unsigned: bool,
    },
    QSub {
        unsigned: bool,
    },
    Shl {
        unsigned: bool,
        round: bool,
        saturate: bool,
    },
    Abd {
        unsigned: bool,
    },
    Aba {
        unsigned: bool,
    },
    QDMulh {
        round: bool,
    },
    Pairwise(fn(u32, u64, u64) -> u64),
}

/// Carry-less multiplication of two bytes (A8.8.351, `PolynomialMult`).
fn poly_mul(a: u64, b: u64) -> u64 {
    (0..8)
        .filter(|i| b & (1 << i) != 0)
        .fold(0, |acc, i| acc ^ ((a & 0xff) << i))
}

impl Binary {
    /// Table A7-9. Size selects the operation for the logical group.
    /// Halving, comparison, extremum, absolute difference and multiply
    /// have no 64-bit elements.
    fn decode(a: u32, b: bool, u: bool, size: u32) -> Option<Self> {
        use Binary::*;
        use Logic::*;
        let small = size < 3;
        Some(match (a, b, u) {
            (0, false, _) if small => Halve {
                unsigned: u,
                round: false,
                subtract: false,
            },
            (0, true, _) => QAdd { unsigned: u },
            (1, false, _) if small => Halve {
                unsigned: u,
                round: true,
                subtract: false,
            },
            (1, true, false) => Logical([And, Bic, Orr, Orn][size as usize]),
            (1, true, true) => Logical([Eor, Bsl, Bit, Bif][size as usize]),
            (2, false, _) if small => Halve {
                unsigned: u,
                round: false,
                subtract: true,
            },
            (2, true, _) => QSub { unsigned: u },
            (4 | 5, _, _) => Shl {
                unsigned: u,
                round: a == 5,
                saturate: b,
            },
            (8, false, false) => Integer(Packed::Add),
            (8, false, true) => Integer(Packed::Sub),
            _ if !small => return None,
            (3, false, false) => Integer(Packed::Sgt),
            (3, false, true) => Integer(Packed::Ugt),
            (3, true, false) => Integer(Packed::Sge),
            (3, true, true) => Integer(Packed::Uge),
            (6, false, false) => Integer(Packed::Smax),
            (6, false, true) => Integer(Packed::Umax),
            (6, true, false) => Integer(Packed::Smin),
            (6, true, true) => Integer(Packed::Umin),
            (7, false, _) => Abd { unsigned: u },
            (7, true, _) => Aba { unsigned: u },
            (8, true, false) => Integer(Packed::Test),
            (8, true, true) => Integer(Packed::Eq),
            (9, false, false) => Mla,
            (9, false, true) => Mls,
            (9, true, false) => Mul,
            (9, true, true) if size == 0 => PolyMul,
            (10, false, false) => Pairwise(lane::smax),
            (10, false, true) => Pairwise(lane::umax),
            (10, true, false) => Pairwise(lane::smin),
            (10, true, true) => Pairwise(lane::umin),
            (11, false, _) if size != 0 => QDMulh { round: u },
            (11, true, false) => Pairwise(lane::add),
            _ => return None,
        })
    }

    /// One D register of the result and whether any lane saturated.
    fn apply(&self, size: u32, d: u64, n: u64, m: u64) -> (u64, bool) {
        use Binary::*;
        use Logic::*;
        let plain = |x| (x, false);
        let lanes = |f: &dyn Fn(u64, u64, u64) -> (u64, bool)| {
            let (mut result, mut saturated) = (0, false);
            for index in 0..(8 >> size) {
                let elem = |word| lane::elem(u128::from(word), size, index);
                let (value, q) = f(elem(d), elem(n), elem(m));
                result = lane::set_elem(result, size, index, value);
                saturated |= q;
            }
            (result as u64, saturated)
        };
        let simple = |f: fn(u32, u64, u64) -> u64| lanes(&|_, n, m| (f(size, n, m), false));
        match *self {
            Logical(op) => plain(match op {
                And => n & m,
                Bic => n & !m,
                Orr => n | m,
                Orn => n | !m,
                Eor => n ^ m,
                Bsl => (n & d) | (m & !d),
                Bit => (n & m) | (d & !m),
                Bif => (n & !m) | (d & m),
            }),
            Integer(Packed::Add) => simple(lane::add),
            Integer(Packed::Sub) => simple(lane::sub),
            Mul => simple(lane::mul),
            Mla => lanes(&|d, n, m| (lane::add(size, d, lane::mul(size, n, m)), false)),
            Mls => lanes(&|d, n, m| (lane::sub(size, d, lane::mul(size, n, m)), false)),
            PolyMul => lanes(&|_, n, m| (poly_mul(n, m) & 0xff, false)),
            Integer(Packed::Eq) => simple(lane::cmeq),
            Integer(Packed::Test) => simple(lane::cmtst),
            Integer(Packed::Sge) => simple(lane::cmge),
            Integer(Packed::Sgt) => simple(lane::cmgt),
            Integer(Packed::Uge) => simple(lane::cmhs),
            Integer(Packed::Ugt) => simple(lane::cmhi),
            Integer(Packed::Smax) => simple(lane::smax),
            Integer(Packed::Smin) => simple(lane::smin),
            Integer(Packed::Umax) => simple(lane::umax),
            Integer(Packed::Umin) => simple(lane::umin),
            Halve {
                unsigned,
                round,
                subtract,
            } => lanes(&|_, n, m| (lane::halve(size, n, m, !unsigned, round, subtract), false)),
            QAdd { unsigned: true } => lanes(&|_, n, m| lane::uqadd(size, n, m)),
            QAdd { unsigned: false } => lanes(&|_, n, m| lane::sqadd(size, n, m)),
            QSub { unsigned: true } => lanes(&|_, n, m| lane::uqsub(size, n, m)),
            QSub { unsigned: false } => lanes(&|_, n, m| lane::sqsub(size, n, m)),
            // A8.8.396: the value comes from Dm and the signed count
            // from the low byte of each Dn lane.
            Shl {
                unsigned,
                round,
                saturate,
            } => {
                let to = match (saturate, unsigned) {
                    (false, _) => SatTo::Wrap,
                    (true, true) => SatTo::Unsigned,
                    (true, false) => SatTo::Signed,
                };
                lanes(&|_, n, m| lane::shift_reg(size, m, n, !unsigned, round, to))
            }
            Abd { unsigned: true } => simple(lane::uabd),
            Abd { unsigned: false } => simple(lane::sabd),
            Aba { unsigned } => lanes(&|d, n, m| {
                let diff = if unsigned {
                    lane::uabd(size, n, m)
                } else {
                    lane::sabd(size, n, m)
                };
                (lane::add(size, d, diff), false)
            }),
            QDMulh { round } => lanes(&|_, n, m| lane::sqdmulh(size, n, m, round)),
            Pairwise(op) => {
                // A8.8.362 and A8.8.365. Pair adjacent lanes of Dn,
                // then of Dm. Read both before the destination changes.
                let source = u128::from(n) | (u128::from(m) << 64);
                let mut result = 0;
                for index in 0..(8 >> size) {
                    let a = lane::elem(source, size, 2 * index);
                    let b = lane::elem(source, size, 2 * index + 1);
                    result = lane::set_elem(result, size, index, op(size, a, b));
                }
                plain(result as u64)
            }
        }
    }
}

/// Table A7-9, the single-precision rows.
#[derive(Clone, Copy)]
enum Float {
    Add,
    Sub,
    Mul,
    Mla,
    Mls,
    Fma,
    Fms,
    Abd,
    Compare(Compare),
    Max,
    Min,
    MaxNum,
    MinNum,
    RecipStep,
    RSqrtStep,
}

impl Float {
    fn apply(self, d: u64, n: u64, m: u64) -> fp::Out {
        let env = fp::standard();
        match self {
            Float::Add => vfp::add(false, n, m, env),
            Float::Sub => vfp::sub(false, n, m, env),
            Float::Mul => vfp::mul(false, n, m, env),
            // A8.8.337: the unfused forms round the product, then the sum.
            Float::Mla => vfp::mul_acc(false, d, n, m, false, false, env),
            Float::Mls => vfp::mul_acc(false, d, n, m, true, false, env),
            Float::Fma => crate::fma32::mul_add_g::<B32>(d, n, m, env),
            Float::Fms => crate::fma32::mul_add_g::<B32>(d, vfp::neg(false, n), m, env),
            Float::Abd => {
                let (value, flags) = vfp::sub(false, n, m, env);
                (vfp::abs(false, value), flags)
            }
            Float::Compare(kind) => fp::compare(kind, n, m, env),
            Float::Max => fp::max_min::<B32>(n, m, false, env),
            Float::Min => fp::max_min::<B32>(n, m, true, env),
            Float::MaxNum => fp::max_min_num::<B32>(n, m, false, env),
            Float::MinNum => fp::max_min_num::<B32>(n, m, true, env),
            Float::RecipStep => fp::step(n, m, false, env),
            Float::RSqrtStep => fp::step(n, m, true, env),
        }
    }
}

/// The comparisons against zero of table A7-13.
#[derive(Clone, Copy)]
enum Zero {
    Gt,
    Ge,
    Eq,
    Le,
    Lt,
}

#[derive(Clone, Copy)]
enum FloatUnary {
    Abs,
    Neg,
    Zero(Zero),
    RecipEstimate,
    RSqrtEstimate,
    FromFixed {
        unsigned: bool,
        fbits: u32,
    },
    ToFixed {
        unsigned: bool,
        fbits: u32,
        round: Round,
    },
    RoundInt {
        round: Round,
        exact: bool,
    },
}

impl FloatUnary {
    fn apply(self, m: u64) -> fp::Out {
        let env = fp::standard();
        match self {
            FloatUnary::Abs => (vfp::abs(false, m), Flags::NONE),
            FloatUnary::Neg => (vfp::neg(false, m), Flags::NONE),
            FloatUnary::Zero(Zero::Gt) => fp::compare(Compare::Gt, m, 0, env),
            FloatUnary::Zero(Zero::Ge) => fp::compare(Compare::Ge, m, 0, env),
            FloatUnary::Zero(Zero::Eq) => fp::compare(Compare::Eq, m, 0, env),
            FloatUnary::Zero(Zero::Le) => fp::compare(Compare::Ge, 0, m, env),
            FloatUnary::Zero(Zero::Lt) => fp::compare(Compare::Gt, 0, m, env),
            FloatUnary::RecipEstimate => fp::recip_estimate_f32(m, env),
            FloatUnary::RSqrtEstimate => fp::rsqrt_estimate_f32(m, env),
            FloatUnary::FromFixed { unsigned, fbits } => {
                vfp::from_fixed(false, m as u32, 32, fbits, unsigned, env)
            }
            FloatUnary::ToFixed {
                unsigned,
                fbits,
                round,
            } => {
                let (value, flags) = vfp::to_fixed(false, m, 32, fbits, unsigned, env.round(round));
                (u64::from(value), flags)
            }
            FloatUnary::RoundInt { round, exact } => {
                fp::round_int::<B32>(m, env.round(round), exact)
            }
        }
    }
}

/// Table A7-12, the forms that keep the element width.
#[derive(Clone, Copy)]
enum Shift {
    Right {
        unsigned: bool,
        round: bool,
        accumulate: bool,
    },
    Left,
    InsertRight,
    InsertLeft,
    QLeft {
        source_unsigned: bool,
        unsigned: bool,
    },
}

impl Shift {
    fn apply(self, size: u32, amount: u32, d: u64, m: u64) -> (u64, bool) {
        let ones = lane::trunc(u64::MAX, size);
        match self {
            Shift::Right {
                unsigned,
                round,
                accumulate,
            } => {
                let count = -(amount as i32);
                let (value, _) = lane::shift_by(size, m, count, !unsigned, round, SatTo::Wrap);
                let value = if accumulate {
                    lane::add(size, d, value)
                } else {
                    value
                };
                (value, false)
            }
            Shift::Left => (lane::trunc(m << amount, size), false),
            // A8.8.398 and A8.8.409: the shifted-in positions keep Dd.
            Shift::InsertRight => {
                let mask = ones.checked_shr(amount).unwrap_or(0);
                let moved = m.checked_shr(amount).unwrap_or(0);
                ((d & !mask) | (moved & mask), false)
            }
            Shift::InsertLeft => {
                let mask = (ones << amount) & ones;
                ((d & !mask) | ((m << amount) & mask), false)
            }
            Shift::QLeft {
                source_unsigned,
                unsigned,
            } => {
                let to = if unsigned {
                    SatTo::Unsigned
                } else {
                    SatTo::Signed
                };
                lane::shift_by(size, m, amount as i32, !source_unsigned, false, to)
            }
        }
    }
}

/// Table A7-10: results twice as wide as the operands.
#[derive(Clone, Copy)]
enum Long {
    Add,
    Sub,
    Abd,
    Aba,
    Mul,
    Mla,
    Mls,
    QDMul,
    QDMla,
    QDMls,
    PolyMul,
}

impl Long {
    /// `size` is the operand width. `d` is the old double-width lane.
    fn apply(self, size: u32, unsigned: bool, d: u64, n: u64, m: u64) -> (u64, bool) {
        let wide = size + 1;
        let value = |x| lane::value_of(x, size, !unsigned);
        let fit = |x: i128| lane::trunc(x as u64, wide);
        let diff = (value(n) - value(m)).unsigned_abs() as u64;
        let product = fit(value(n) * value(m));
        match self {
            Long::Add => (fit(value(n) + value(m)), false),
            Long::Sub => (fit(value(n) - value(m)), false),
            Long::Abd => (lane::trunc(diff, wide), false),
            Long::Aba => (lane::add(wide, d, diff), false),
            Long::Mul => (product, false),
            Long::Mla => (lane::add(wide, d, product), false),
            Long::Mls => (lane::sub(wide, d, product), false),
            Long::QDMul => lane::sqdmull(size, n, m),
            Long::QDMla | Long::QDMls => {
                let (product, q1) = lane::sqdmull(size, n, m);
                let (value, q2) = if matches!(self, Long::QDMla) {
                    lane::sqadd(wide, d, product)
                } else {
                    lane::sqsub(wide, d, product)
                };
                (value, q1 | q2)
            }
            Long::PolyMul => (poly_mul(n, m), false),
        }
    }
}

/// Table A7-13, the integer rows that keep the element width.
#[derive(Clone, Copy)]
enum Unary {
    Cls,
    Clz,
    Cnt,
    Mvn,
    QAbs,
    QNeg,
    Abs,
    Neg,
    Zero(Zero),
    RecipEstimate,
    RSqrtEstimate,
}

impl Unary {
    fn apply(self, size: u32, m: u64) -> (u64, bool) {
        let plain = |x| (x, false);
        let signed = lane::sext(m, size);
        match self {
            Unary::Cls => plain(lane::cls(size, m)),
            Unary::Clz => plain(lane::clz(size, m)),
            Unary::Cnt => plain(u64::from(m.count_ones())),
            Unary::Mvn => plain(lane::trunc(!m, size)),
            Unary::QAbs => lane::sqabs(size, m),
            Unary::QNeg => lane::sqneg(size, m),
            Unary::Abs => plain(lane::abs(size, m)),
            Unary::Neg => plain(lane::neg(size, m)),
            Unary::Zero(kind) => plain(lane::mask_of(
                match kind {
                    Zero::Gt => signed > 0,
                    Zero::Ge => signed >= 0,
                    Zero::Eq => signed == 0,
                    Zero::Le => signed <= 0,
                    Zero::Lt => signed < 0,
                },
                size,
            )),
            Unary::RecipEstimate => plain(fp::recip_estimate_u32(m)),
            Unary::RSqrtEstimate => plain(fp::rsqrt_estimate_u32(m)),
        }
    }
}

/// Table A7-14 and AdvSIMDExpandImm. A zero immediate with a shift or
/// inserted low ones is UNPREDICTABLE. Choose Undefined consistently.
fn immediate(word: u32, u: bool) -> Option<Operation> {
    let cmode = (word >> 8) & 15;
    let op = word & 32 != 0;
    let imm = (u32::from(u) << 7) | ((word >> 12) & 0x70) | (word & 15);
    if imm == 0 && !matches!(cmode, 0 | 1 | 8 | 9 | 14 | 15) {
        return None;
    }
    let value = if cmode == 15 && !op {
        lane::replicate(super::super::vfp::expand_imm(imm as u8, false), 2)
    } else {
        lane::expand_int_imm(op, cmode, imm)?
    };
    let (op, value) = match (op, cmode < 12 && cmode & 1 != 0) {
        (false, true) => (Immediate::Or, value),
        (true, true) => (Immediate::Clear, value),
        (true, false) if cmode != 14 => (Immediate::Move, !value),
        _ => (Immediate::Move, value),
    };
    Some(Operation::Immediate { op, value })
}

#[derive(Clone, Copy)]
struct Memory {
    load: bool,
    rn: u8,
    rm: u8,
    size: u32,
    alignment: u32,
    transfer: Transfer,
}

#[derive(Clone, Copy)]
enum Transfer {
    Multiple,
    /// `count`-element structures whose members go to registers `inc`
    /// apart, `regs` adjacent registers per member.
    Interleaved {
        count: u8,
        inc: u8,
    },
    Lane {
        index: u32,
        stride: u8,
    },
    All {
        stride: u8,
    },
}

fn memory(word: u32, d: u8) -> Option<Vector> {
    let rn = ((word >> 16) & 15) as u8;
    let load = word & (1 << 21) != 0;
    if rn == 15 {
        return None;
    }
    let (regs, size, alignment, transfer) = if word & (1 << 23) == 0 {
        // A8.8.320, .323, .326, .329 and the matching stores. The type
        // field selects the structure size and the register spacing.
        let align = (word >> 4) & 3;
        let size = (word >> 6) & 3;
        let ty = (word >> 8) & 15;
        let inc = 1 + (ty & 1) as u8;
        let structures =
            |count, regs| (size != 3).then_some((regs, Transfer::Interleaved { count, inc }));
        let (regs, transfer) = match ty {
            7 if align <= 1 => (1, Transfer::Multiple),
            10 if align <= 2 => (2, Transfer::Multiple),
            6 if align <= 1 => (3, Transfer::Multiple),
            2 => (4, Transfer::Multiple),
            8 | 9 if align != 3 => structures(2, 1)?,
            3 => structures(2, 2)?,
            4 | 5 if align <= 1 => structures(3, 1)?,
            0 | 1 => structures(4, 1)?,
            _ => return None,
        };
        (
            regs,
            size,
            if align == 0 { 1 } else { 4 << align },
            transfer,
        )
    } else {
        let regs = ((word >> 8) & 3) as u8 + 1;
        let size = (word >> 10) & 3;
        let field = (word >> 4) & 15;
        if size == 3 {
            // A8.8.322, .325, .328, .331. VLD1 replicates a single read
            // to one or two consecutive D registers. For VLD2/3/4 T sets
            // the spacing between successive structure elements.
            if !load {
                return None;
            }
            let a = field & 1 != 0;
            let (size, alignment) = match (regs, field >> 2, a) {
                (4, 3, true) => (2, 16),
                (_, 3, _) | (1, 0, true) | (3, _, true) => return None,
                (4, 2, true) => (2, 8),
                (_, size, true) => (size, u32::from(regs) << size),
                (_, size, false) => (size, 1),
            };
            let stride = 1 + ((field >> 1) & 1) as u8;
            (regs, size, alignment, Transfer::All { stride })
        } else {
            // A8.8.321, .324, .327, .330 and the corresponding VSTs.
            // index_align encodes an index and, for halfwords and
            // words with multiple elements, a register stride.
            let index = field >> (size + 1);
            let stride = if size > 0 && (field >> size) & 1 != 0 {
                2
            } else {
                1
            };
            if regs == 1 && stride != 1 {
                return None;
            }
            let align = field & if size == 2 { 3 } else { 1 };
            let alignment = match (regs, size, align) {
                (_, _, 0) => 1,
                (1, 1, 1) => 2,
                (1, 2, 3) => 4,
                (2, _, 1) => 2 << size,
                (4, 2, 1 | 2) => 4 << align,
                (4, 0 | 1, 1) => 4 << size,
                _ => return None,
            };
            (regs, size, alignment, Transfer::Lane { index, stride })
        }
    };
    let last = match transfer {
        Transfer::Multiple => regs - 1,
        Transfer::Interleaved { count, inc } => (count - 1) * inc + regs - 1,
        Transfer::All { stride } if regs == 1 => stride - 1,
        Transfer::All { stride } | Transfer::Lane { stride, .. } => (regs - 1) * stride,
    };
    if d + last >= 32 {
        return None;
    }
    Some(Vector {
        d,
        regs,
        operation: Operation::Memory(Memory {
            load,
            rn,
            rm: (word & 15) as u8,
            size,
            alignment,
            transfer,
        }),
    })
}

/// DDI 0406C A7.8 and A8.8.314, .341, .342. VDUP uses bit 21
/// for Q. VMOV uses it as the high bit of the lane index.
fn core_transfer(word: u32, thumb: bool) -> Option<Vector> {
    let rt = ((word >> 12) & 15) as u8;
    if rt == 15 || (thumb && rt == 13) {
        return None;
    }
    let d = (((word >> 16) & 15) | ((word >> 3) & 16)) as u8;
    let to_core = word & (1 << 20) != 0;
    let u = word & (1 << 23) != 0;
    let byte = word & (1 << 22) != 0;
    let q = word & (1 << 21) != 0;
    let opc2 = (word >> 5) & 3;
    if !to_core && u {
        if q && d & 1 != 0 {
            return None;
        }
        let size = match (byte, opc2) {
            (true, 0) => 0,
            (false, 1) => 1,
            (false, 0) => 2,
            _ => return None,
        };
        return Some(Vector {
            d,
            regs: if q { 2 } else { 1 },
            operation: Operation::Duplicate { rt, size },
        });
    }
    let index = (u32::from(q) << 2) | opc2;
    let (size, index) = match (byte, opc2 & 1) {
        (true, _) => (0, index),
        (false, 1) => (1, index >> 1),
        // Word transfers are handled by VFP and the rest are reserved.
        _ => return None,
    };
    Some(Vector {
        d,
        regs: 1,
        operation: Operation::Scalar {
            rt,
            size,
            index,
            to_core,
            unsigned: u,
        },
    })
}

/// Table A7-9: three registers of the same length.
fn same(word: u32, d: u8, n: u8, m: u8, u: bool) -> Option<Vector> {
    let q = word & 64 != 0;
    if q && (d | n | m) & 1 != 0 {
        return None;
    }
    let size = (word >> 20) & 3;
    let high = size & 2 != 0;
    // Bit 20 selects half precision, which this part lacks.
    let float = |op| {
        (size & 1 == 0).then_some(Operation::Float {
            op,
            n,
            m,
            scalar: None,
        })
    };
    let pair = |op| (size & 1 == 0 && !q).then_some(Operation::FloatPair { op, n, m });
    let pick = |high_op, low_op| if high { high_op } else { low_op };
    let operation = match ((word >> 8) & 15, word & 16 != 0, u) {
        (12, true, false) => float(pick(Float::Fms, Float::Fma))?,
        (13, false, false) => float(pick(Float::Sub, Float::Add))?,
        (13, false, true) if high => float(Float::Abd)?,
        (13, false, true) => pair(Float::Add)?,
        (13, true, false) => float(pick(Float::Mls, Float::Mla))?,
        (13, true, true) if !high => float(Float::Mul)?,
        (14, false, false) if !high => float(Float::Compare(Compare::Eq))?,
        (14, false, true) => float(Float::Compare(if high { Compare::Gt } else { Compare::Ge }))?,
        (14, true, true) => float(Float::Compare(if high {
            Compare::AbsGt
        } else {
            Compare::AbsGe
        }))?,
        (15, false, false) => float(pick(Float::Min, Float::Max))?,
        (15, false, true) => pair(pick(Float::Min, Float::Max))?,
        (15, true, false) => float(pick(Float::RSqrtStep, Float::RecipStep))?,
        (15, true, true) => float(pick(Float::MinNum, Float::MaxNum))?,
        (12..=15, _, _) => return None,
        (a, b, _) => {
            let op = Binary::decode(a, b, u, size)?;
            if q && matches!(op, Binary::Pairwise(_)) {
                return None;
            }
            Operation::Register {
                op,
                n,
                m,
                size,
                scalar: None,
            }
        }
    };
    Some(Vector {
        d,
        regs: if q { 2 } else { 1 },
        operation,
    })
}

/// Table A7-12: two registers and a shift amount. `L:imm6` encodes the
/// element width in its leading one and the count in the bits below.
fn shift(word: u32, d: u8, m: u8, u: bool) -> Option<Vector> {
    let q = word & 64 != 0;
    let imm = ((word >> 16) & 63) | ((word >> 1) & 64);
    let size = imm.ilog2() - 3;
    let bits = 8 << size;
    let left = imm - bits;
    let right = 2 * bits - imm;
    let a = (word >> 8) & 15;
    if a >= 8 {
        // Narrowing, widening and fixed-point forms use bit 7 as an
        // opcode bit rather than as part of the width.
        if imm >= 64 {
            return None;
        }
        let narrow = |signed, to| {
            (m & 1 == 0).then_some((
                1,
                Operation::Narrow {
                    m,
                    size,
                    shift: right,
                    signed,
                    round: q,
                    to,
                },
            ))
        };
        let (regs, operation) = match (a, u) {
            (8, false) => narrow(false, SatTo::Wrap)?,
            (8, true) => narrow(true, SatTo::Unsigned)?,
            (9, false) => narrow(true, SatTo::Signed)?,
            (9, true) => narrow(false, SatTo::Unsigned)?,
            (10, _) if !q && d & 1 == 0 && size < 3 => (
                2,
                Operation::Widen {
                    m,
                    size,
                    shift: left,
                    signed: !u,
                },
            ),
            // A8.8.307: 64 - imm6 fraction bits, so imm6 below 32 is
            // not a 32-bit conversion.
            (14 | 15, _) if imm >= 32 && !(q && (d | m) & 1 != 0) => {
                let fbits = 64 - imm;
                let op = if a == 14 {
                    FloatUnary::FromFixed { unsigned: u, fbits }
                } else {
                    FloatUnary::ToFixed {
                        unsigned: u,
                        fbits,
                        round: Round::TowardZero,
                    }
                };
                (if q { 2 } else { 1 }, Operation::FloatUnary { op, m })
            }
            _ => return None,
        };
        return Some(Vector { d, regs, operation });
    }
    if q && (d | m) & 1 != 0 {
        return None;
    }
    let right_shift = |round, accumulate| {
        (
            Shift::Right {
                unsigned: u,
                round,
                accumulate,
            },
            right,
        )
    };
    let (op, amount) = match (a, u) {
        (0, _) => right_shift(false, false),
        (1, _) => right_shift(false, true),
        (2, _) => right_shift(true, false),
        (3, _) => right_shift(true, true),
        (4, true) => (Shift::InsertRight, right),
        (5, false) => (Shift::Left, left),
        (5, true) => (Shift::InsertLeft, left),
        (6, true) => (
            Shift::QLeft {
                source_unsigned: false,
                unsigned: true,
            },
            left,
        ),
        (7, _) => (
            Shift::QLeft {
                source_unsigned: u,
                unsigned: u,
            },
            left,
        ),
        _ => return None,
    };
    Some(Vector {
        d,
        regs: if q { 2 } else { 1 },
        operation: Operation::Shift {
            op,
            m,
            size,
            amount,
        },
    })
}

/// Table A7-10: three registers of different lengths.
fn long(word: u32, d: u8, n: u8, m: u8, u: bool) -> Option<Vector> {
    let size = (word >> 20) & 3;
    let a = (word >> 8) & 15;
    let long = |op| {
        (d & 1 == 0).then_some(Operation::Long {
            op,
            n,
            m,
            size,
            unsigned: u,
            scalar: None,
        })
    };
    let (regs, operation) = match (a, u) {
        (0, _) => (2, long(Long::Add)?),
        (2, _) => (2, long(Long::Sub)?),
        (1 | 3, _) if (d | n) & 1 == 0 => (
            2,
            Operation::Wide {
                n,
                m,
                size,
                unsigned: u,
                subtract: a == 3,
            },
        ),
        (4 | 6, _) if (n | m) & 1 == 0 => (
            1,
            Operation::High {
                n,
                m,
                size,
                round: u,
                subtract: a == 6,
            },
        ),
        (5, _) => (2, long(Long::Aba)?),
        (7, _) => (2, long(Long::Abd)?),
        (8, _) => (2, long(Long::Mla)?),
        (10, _) => (2, long(Long::Mls)?),
        (12, _) => (2, long(Long::Mul)?),
        (9, false) if size != 0 => (2, long(Long::QDMla)?),
        (11, false) if size != 0 => (2, long(Long::QDMls)?),
        (13, false) if size != 0 => (2, long(Long::QDMul)?),
        // Size 2 would be the Cryptographic Extension's VMULL.P64.
        (14, false) if size == 0 => (2, long(Long::PolyMul)?),
        _ => return None,
    };
    Some(Vector { d, regs, operation })
}

/// Table A7-11: two registers and a scalar. The scalar is a lane of
/// D0-D7 (halfwords) or D0-D15 (words), and bit 24 selects Q.
fn by_scalar(word: u32, d: u8, n: u8, q: bool) -> Option<Vector> {
    let size = (word >> 20) & 3;
    let (m, index) = match size {
        1 => ((word & 7) as u8, ((word >> 4) & 2) | ((word >> 3) & 1)),
        2 => ((word & 15) as u8, (word >> 5) & 1),
        _ => return None,
    };
    let scalar = Some(index);
    let a = (word >> 8) & 15;
    let same = |op| {
        (!(q && (d | n) & 1 != 0)).then_some((
            if q { 2 } else { 1 },
            Operation::Register {
                op,
                n,
                m,
                size,
                scalar,
            },
        ))
    };
    let float = |op| {
        (size == 2 && !(q && (d | n) & 1 != 0))
            .then_some((if q { 2 } else { 1 }, Operation::Float { op, n, m, scalar }))
    };
    let long = |op, unsigned| {
        (d & 1 == 0).then_some((
            2,
            Operation::Long {
                op,
                n,
                m,
                size,
                unsigned,
                scalar,
            },
        ))
    };
    let (regs, operation) = match a {
        0 => same(Binary::Mla)?,
        4 => same(Binary::Mls)?,
        8 => same(Binary::Mul)?,
        1 => float(Float::Mla)?,
        5 => float(Float::Mls)?,
        9 => float(Float::Mul)?,
        2 => long(Long::Mla, q)?,
        6 => long(Long::Mls, q)?,
        10 => long(Long::Mul, q)?,
        3 if !q => long(Long::QDMla, false)?,
        7 if !q => long(Long::QDMls, false)?,
        11 if !q => long(Long::QDMul, false)?,
        12 => same(Binary::QDMulh { round: false })?,
        13 => same(Binary::QDMulh { round: true })?,
        _ => return None,
    };
    Some(Vector { d, regs, operation })
}

/// Table A7-13: two registers, miscellaneous. `A` is bits 17:16 and
/// `B` bits 10:6. DDI 0487 F6.1 adds the directed rounding forms.
fn misc(word: u32, d: u8, m: u8) -> Option<Vector> {
    let q = word & 64 != 0;
    let size = (word >> 18) & 3;
    let b = (word >> 6) & 31;
    let both = if q { 2 } else { 1 };
    let even = !(q && (d | m) & 1 != 0);
    let unary = |op| (even && size < 3).then_some((both, Operation::Unary { op, m, size }));
    let float = |op| (even && size == 2).then_some((both, Operation::FloatUnary { op, m }));
    let narrow = |signed, to| {
        (m & 1 == 0 && size < 3).then_some((
            1,
            Operation::Narrow {
                m,
                size,
                shift: 0,
                signed,
                round: false,
                to,
            },
        ))
    };
    let zero = |kind| {
        if b & 16 != 0 {
            float(FloatUnary::Zero(kind))
        } else {
            unary(Unary::Zero(kind))
        }
    };
    let rint = |round, exact| float(FloatUnary::RoundInt { round, exact });
    let (regs, operation) = match ((word >> 16) & 3, b) {
        // VREV64, VREV32 and VREV16. The element must be smaller than
        // its containing group.
        (0, 0..=5) => {
            let group = 3 - (b >> 1);
            if size >= group || !even {
                return None;
            }
            (both, Operation::Reverse { m, size, group })
        }
        (0, 8..=11 | 24..=27) if even && size < 3 => (
            both,
            Operation::PairLong {
                m,
                size,
                unsigned: b & 2 != 0,
                accumulate: b & 16 != 0,
            },
        ),
        (0, 16 | 17) => unary(Unary::Cls)?,
        (0, 18 | 19) => unary(Unary::Clz)?,
        (0, 20 | 21) if size == 0 => unary(Unary::Cnt)?,
        (0, 22 | 23) if size == 0 => unary(Unary::Mvn)?,
        (0, 28 | 29) => unary(Unary::QAbs)?,
        (0, 30 | 31) => unary(Unary::QNeg)?,
        (1, _) => match (b >> 1) & 7 {
            0 => zero(Zero::Gt)?,
            1 => zero(Zero::Ge)?,
            2 => zero(Zero::Eq)?,
            3 => zero(Zero::Le)?,
            4 => zero(Zero::Lt)?,
            6 if b & 16 != 0 => float(FloatUnary::Abs)?,
            6 => unary(Unary::Abs)?,
            7 if b & 16 != 0 => float(FloatUnary::Neg)?,
            7 => unary(Unary::Neg)?,
            _ => return None,
        },
        (2, 0..=7) => {
            if size == 3 || !even {
                return None;
            }
            let op = match b >> 1 {
                0 if size == 0 => Permutation::Swap,
                1 => Permutation::Transpose,
                2 if q || size != 2 => Permutation::Unzip,
                3 if q || size != 2 => Permutation::Zip,
                _ => return None,
            };
            (both, Operation::Permute { op, m, size })
        }
        (2, 8) => narrow(false, SatTo::Wrap)?,
        (2, 9) => narrow(true, SatTo::Unsigned)?,
        (2, 10) => narrow(true, SatTo::Signed)?,
        (2, 11) => narrow(false, SatTo::Unsigned)?,
        // A8.8.386 encoding T2/A2: the shift equals the element width.
        (2, 12) if d & 1 == 0 && size < 3 => (
            2,
            Operation::Widen {
                m,
                size,
                shift: 8 << size,
                signed: false,
            },
        ),
        (2, 16 | 17) => rint(Round::TiesEven, false)?,
        (2, 18 | 19) => rint(Round::TiesEven, true)?,
        (2, 20 | 21) => rint(Round::TiesAway, false)?,
        (2, 22 | 23) => rint(Round::TowardZero, false)?,
        (2, 26 | 27) => rint(Round::TowardNegative, false)?,
        (2, 30 | 31) => rint(Round::TowardPositive, false)?,
        // A8.8.308: bit 8 set widens four halves from Dm into Qd.
        (2, 24 | 28) if size == 1 => {
            let widen = b & 4 != 0;
            if (if widen { d } else { m }) & 1 != 0 {
                return None;
            }
            (if widen { 2 } else { 1 }, Operation::Half { m, widen })
        }
        (3, 0..=15) => float(FloatUnary::ToFixed {
            unsigned: b & 2 != 0,
            fbits: 0,
            round: fp::directed(b >> 2),
        })?,
        (3, 16 | 17) => unary(Unary::RecipEstimate).filter(|_| size == 2)?,
        (3, 18 | 19) => unary(Unary::RSqrtEstimate).filter(|_| size == 2)?,
        (3, 20 | 21) => float(FloatUnary::RecipEstimate)?,
        (3, 22 | 23) => float(FloatUnary::RSqrtEstimate)?,
        (3, 24..=27) => float(FloatUnary::FromFixed {
            unsigned: b & 2 != 0,
            fbits: 0,
        })?,
        (3, 28..=31) => float(FloatUnary::ToFixed {
            unsigned: b & 2 != 0,
            fbits: 0,
            round: Round::TowardZero,
        })?,
        _ => return None,
    };
    Some(Vector { d, regs, operation })
}

/// The encodings Armv8 gave the Cryptographic Extension (DDI 0487 F6.1.1
/// onwards), which are holes in the Armv7 tables. `None` is "not in that
/// space"; `Some(None)` is a hole that stays UNDEFINED -- a wrong `size`, or
/// `Q` clear on a three-register form.
fn crypto(word: u32, u: bool) -> Option<Option<Crypto>> {
    let size = (word >> 20) & 3;
    if word & 0x0080_0f10 == 0x0000_0c00 {
        // Three registers of the same length, A = 0b1100, B = 0.
        let op = match (u, size) {
            (false, 0) => Crypto::Sha1c,
            (false, 1) => Crypto::Sha1p,
            (false, 2) => Crypto::Sha1m,
            (false, _) => Crypto::Sha1su0,
            (true, 0) => Crypto::Sha256h,
            (true, 1) => Crypto::Sha256h2,
            (true, 2) => Crypto::Sha256su1,
            (true, _) => return Some(None),
        };
        return Some((word & 64 != 0).then_some(op));
    }
    if !u && word & 0x00b0_0f50 == 0x00a0_0e00 {
        // VMULL with op = 1 (polynomial) and size = 0b10.
        return Some(Some(Crypto::Pmull64));
    }
    if u && word & 0x00b0_0810 == 0x00b0_0000 {
        // Two registers, miscellaneous: A is bits 17:16, B bits 10:6, and
        // each instruction has the one `size` (bits 19:18) it allows.
        let (a, b) = ((word >> 16) & 3, (word >> 6) & 31);
        let (op, size) = match (a, b) {
            (0, 0b01100) => (Crypto::Aese, 0),
            (0, 0b01101) => (Crypto::Aesd, 0),
            (0, 0b01110) => (Crypto::Aesmc, 0),
            (0, 0b01111) => (Crypto::Aesimc, 0),
            (1, 0b01011) => (Crypto::Sha1h, 2),
            (2, 0b01110) => (Crypto::Sha1su1, 2),
            (2, 0b01111) => (Crypto::Sha256su0, 2),
            _ => return None,
        };
        return Some(((word >> 18) & 3 == size).then_some(op));
    }
    None
}

fn decode(word: u32, thumb: bool) -> Option<Vector> {
    if word >> 28 != 15 && word & 0x0f00_0f1f == 0x0e00_0b10 {
        return core_transfer(word, thumb);
    }
    let d = (((word >> 12) & 15) | ((word >> 18) & 16)) as u8;
    let u = match (thumb, word >> 24) {
        (true, 0xf9) | (false, 0xf4) if word & 0x0010_0000 == 0 => return memory(word, d),
        (true, 0xef) | (false, 0xf2) => false,
        (true, 0xff) | (false, 0xf3) => true,
        _ => return None,
    };
    let n = (((word >> 16) & 15) | ((word >> 3) & 16)) as u8;
    let m = ((word & 15) | ((word >> 1) & 16)) as u8;
    let q = word & 64 != 0;
    if let Some(op) = crypto(word, u) {
        // Every register field names a Q register, VMULL's sources apart;
        // the two-register forms have no Vn.
        let odd = match op {
            Some(Crypto::Pmull64) => d,
            _ if word & (1 << 23) == 0 => d | n | m,
            _ => d | m,
        };
        return match op {
            Some(op) if odd & 1 == 0 => Some(Vector {
                d,
                regs: 2,
                operation: Operation::Crypto { op, n, m },
            }),
            _ => None,
        };
    }
    // Table A7-8.
    if word & (1 << 23) == 0 {
        return same(word, d, n, m, u);
    }
    if word & 16 != 0 {
        if word & 0x0038_0080 != 0 {
            return shift(word, d, m, u);
        }
        if q && d & 1 != 0 {
            return None;
        }
        return Some(Vector {
            d,
            regs: if q { 2 } else { 1 },
            operation: immediate(word, u)?,
        });
    }
    if word & 0x0030_0000 != 0x0030_0000 {
        return if q {
            by_scalar(word, d, n, u)
        } else {
            long(word, d, n, m, u)
        };
    }
    if u && word & 0x800 == 0 {
        return misc(word, d, m);
    }
    if u && word & 0xc00 == 0x800 {
        // A8.8.419 VTBL/VTBX always operate on a single D. Bit 6 selects
        // whether out-of-range indices preserve the destination byte.
        let len = ((word >> 8) & 3) as u8 + 1;
        if n + len > 32 {
            return None;
        }
        return Some(Vector {
            d,
            regs: 1,
            operation: Operation::Table { n, m, len, keep: q },
        });
    }
    if q && d & 1 != 0 {
        return None;
    }
    let operation = if !u {
        // A8.8.316 VEXT selects a byte offset in the concatenation m:n.
        let offset = (word >> 8) & 15;
        if (q && (n | m) & 1 != 0) || (!q && offset >= 8) {
            return None;
        }
        Operation::Extract { n, m, offset }
    } else if word & 0xf80 == 0xc00 {
        // A8.8.313 VDUP (scalar). The low set bit in imm4 selects
        // the element width and its upper bits select the source lane.
        let imm4 = (word >> 16) & 15;
        let size = imm4.trailing_zeros();
        if size > 2 {
            return None;
        }
        Operation::Broadcast {
            m,
            size,
            index: imm4 >> (size + 1),
        }
    } else {
        return None;
    };
    Some(Vector {
        d,
        regs: if q { 2 } else { 1 },
        operation,
    })
}

/// One 32-bit lane of a D register.
fn lane32(value: u64, index: u32) -> u64 {
    (value >> (32 * index)) & 0xffff_ffff
}

/// Build a D register from its two 32-bit lanes.
fn words(mut lane: impl FnMut(u32) -> u64) -> u64 {
    (lane(0) & 0xffff_ffff) | (lane(1) << 32)
}

/// A scalar operand repeated across a D register (A7.4.3).
fn scalar_lanes(v: &VfpRegs, m: u8, size: u32, index: u32) -> u64 {
    lane::replicate(lane::elem(u128::from(v.d(m)), size, index), size)
}

fn read_vector(v: &VfpRegs, reg: u8, regs: u8) -> u128 {
    let lo = u128::from(v.d(reg));
    if regs == 1 {
        lo
    } else {
        lo | (u128::from(v.d(reg + 1)) << 64)
    }
}

fn write_vector(v: &mut VfpRegs, reg: u8, regs: u8, x: u128) {
    v.set_d(reg, x as u64);
    if regs == 2 {
        v.set_d(reg + 1, (x >> 64) as u64);
    }
}

/// DDI 0406C B1.11.1, CheckAdvSIMDEnabled. CP10 and CP11 must
/// agree. Treat D32DIS without ASEDIS (UNPREDICTABLE) as disabled.
pub(in crate::aprofile) fn permitted(cpacr: u32, privileged: bool) -> bool {
    let access = (cpacr >> 20) & 15;
    (access == 15 || (access == 5 && privileged)) && cpacr >> 30 == 0
}

/// The part of the interpreter's decode that can run in translated blocks.
/// All legality checks, including D register limits, belong to `decode`.
#[cfg(feature = "cpu-arm-aprofile-lift")]
pub(in crate::aprofile) struct Lifted {
    pub d: u8,
    pub regs: u8,
    pub op: InBlock,
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
#[derive(Clone, Copy)]
pub(in crate::aprofile) enum PackedShift {
    Left,
    Right { unsigned: bool, accumulate: bool },
    InsertLeft,
    InsertRight,
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
pub(in crate::aprofile) enum InBlock {
    Whole {
        rn: u8,
        rm: u8,
        load: bool,
        alignment: u32,
        size: u32,
    },
    Duplicate {
        rt: u8,
        size: u32,
    },
    Broadcast {
        m: u8,
        size: u32,
        index: u32,
    },
    Lane {
        rt: u8,
        size: u32,
        index: u32,
        to_core: bool,
        unsigned: bool,
    },
    Immediate {
        op: Immediate,
        value: u64,
    },
    Integer {
        op: Packed,
        n: u8,
        m: u8,
        size: u32,
    },
    Extract {
        n: u8,
        m: u8,
        offset: u32,
    },
    Shift {
        op: PackedShift,
        m: u8,
        size: u32,
        amount: u32,
    },
    Logical {
        op: Logic,
        n: u8,
        m: u8,
    },
}

#[cfg(feature = "cpu-arm-aprofile-lift")]
pub(in crate::aprofile) fn liftable(word: u32, thumb: bool) -> Option<Lifted> {
    let Vector { d, regs, operation } = decode(word, thumb)?;
    let op = match operation {
        Operation::Memory(Memory {
            load,
            rn,
            rm,
            size,
            alignment,
            transfer: Transfer::Multiple,
        }) => InBlock::Whole {
            rn,
            rm,
            load,
            alignment,
            size,
        },
        Operation::Duplicate { rt, size } => InBlock::Duplicate { rt, size },
        Operation::Broadcast { m, size, index } => InBlock::Broadcast { m, size, index },
        Operation::Scalar {
            rt,
            size,
            index,
            to_core,
            unsigned,
        } => InBlock::Lane {
            rt,
            size,
            index,
            to_core,
            unsigned,
        },
        Operation::Immediate { op, value } => InBlock::Immediate { op, value },
        Operation::Register {
            op: Binary::Integer(op),
            n,
            m,
            size,
            scalar: None,
        } => InBlock::Integer { op, n, m, size },
        Operation::Extract { n, m, offset } => InBlock::Extract { n, m, offset },
        Operation::Shift {
            op,
            m,
            size,
            amount,
        } => {
            let op = match op {
                Shift::Left => PackedShift::Left,
                Shift::Right {
                    unsigned,
                    round: false,
                    accumulate,
                } => PackedShift::Right {
                    unsigned,
                    accumulate,
                },
                Shift::InsertRight => PackedShift::InsertRight,
                Shift::InsertLeft => PackedShift::InsertLeft,
                _ => return None,
            };
            InBlock::Shift {
                op,
                m,
                size,
                amount,
            }
        }
        Operation::Register {
            op: Binary::Logical(op),
            n,
            m,
            scalar: None,
            ..
        } => InBlock::Logical { op, n, m },
        _ => return None,
    };
    Some(Lifted { d, regs, op })
}

impl Exec<'_> {
    pub(super) fn execute_neon(&mut self, word: u32) -> Ex {
        let Some(Vector { d, regs, operation }) = decode(word, self.flag(psr::T)) else {
            self.undefined_instruction();
            return Ok(());
        };
        // UNDEFINED on a part without the extension, whatever CPACR says.
        if matches!(operation, Operation::Crypto { .. }) && !self.lines.crypto() {
            self.undefined_instruction();
            return Ok(());
        }
        if !permitted(self.regime.cp_access, self.privileged()) || !self.state.vfp.enabled() {
            self.fp_access_denied();
            return Ok(());
        }
        match operation {
            Operation::Crypto { op, n, m } => {
                use crate::crypto as c;
                let v = &mut self.state.vfp;
                let (qd, qn, qm) = (
                    read_vector(v, d, 2),
                    read_vector(v, n & !1, 2),
                    read_vector(v, m & !1, 2),
                );
                let result = match op {
                    Crypto::Aese => c::aes_sub_bytes(c::aes_shift_rows(qd ^ qm)),
                    Crypto::Aesd => c::aes_inv_sub_bytes(c::aes_inv_shift_rows(qd ^ qm)),
                    Crypto::Aesmc => c::aes_mix_columns(qm),
                    Crypto::Aesimc => c::aes_inv_mix_columns(qm),
                    Crypto::Sha1c => c::sha1_hash(c::Sha1Fn::Choose, qd, qn as u32, qm),
                    Crypto::Sha1p => c::sha1_hash(c::Sha1Fn::Parity, qd, qn as u32, qm),
                    Crypto::Sha1m => c::sha1_hash(c::Sha1Fn::Majority, qd, qn as u32, qm),
                    Crypto::Sha1h => u128::from(c::sha1h(qm as u32)),
                    Crypto::Sha1su0 => c::sha1su0(qd, qn, qm),
                    Crypto::Sha1su1 => c::sha1su1(qd, qm),
                    Crypto::Sha256h => c::sha256_hash(qd, qn, qm, true),
                    Crypto::Sha256h2 => c::sha256_hash(qn, qd, qm, false),
                    Crypto::Sha256su0 => c::sha256su0(qd, qm),
                    Crypto::Sha256su1 => c::sha256su1(qd, qn, qm),
                    Crypto::Pmull64 => c::clmul::<64>(v.d(n), v.d(m)),
                };
                write_vector(v, d, 2, result);
            }
            Operation::Permute { op, m, size } => {
                let v = &mut self.state.vfp;
                let read = |reg| read_vector(v, reg, regs);
                // For d == m the architecture leaves the result UNKNOWN.
                let values = if d == m {
                    [0; 2]
                } else {
                    op.apply([read(d), read(m)], size, regs)
                };
                for (reg, x) in [d, m].into_iter().zip(values) {
                    write_vector(v, reg, regs, x);
                }
            }
            Operation::Widen {
                m,
                size,
                shift,
                signed,
            } => {
                let v = &mut self.state.vfp;
                let src = u128::from(v.d(m));
                let mut result = 0;
                for i in 0..(8 >> size) {
                    let x = lane::elem(src, size, i);
                    let value = if signed {
                        lane::sext(x, size) as u64
                    } else {
                        x
                    };
                    result = lane::set_elem(result, size + 1, i, value << shift);
                }
                write_vector(v, d, 2, result);
            }
            Operation::Narrow {
                m,
                size,
                shift,
                signed,
                round,
                to,
            } => {
                let v = &mut self.state.vfp;
                let src = read_vector(v, m, 2);
                let (mut result, mut saturated) = (0, false);
                for i in 0..(8 >> size) {
                    let x = lane::elem(src, size + 1, i);
                    let (value, q) = lane::shift_narrow(size, x, shift, signed, round, to);
                    result = lane::set_elem(result, size, i, value);
                    saturated |= q;
                }
                v.set_d(d, result as u64);
                self.saturated(saturated);
            }
            Operation::Reverse { m, size, group } => {
                let v = &mut self.state.vfp;
                for i in 0..regs {
                    v.set_d(d + i, lane::rev_within(v.d(m + i), size, group));
                }
            }
            Operation::Broadcast { m, size, index } => {
                let scalar = lane::elem(u128::from(self.state.vfp.d(m)), size, index);
                let value = lane::replicate(scalar, size);
                for i in d..d + regs {
                    self.state.vfp.set_d(i, value);
                }
            }
            Operation::Table { n, m, len, keep } => {
                let v = &mut self.state.vfp;
                let indices = v.d(m).to_le_bytes();
                let mut bytes = if keep { v.d(d).to_le_bytes() } else { [0; 8] };
                for (index, dest) in indices.into_iter().zip(&mut bytes) {
                    if index < len * 8 {
                        *dest = v.d(n + index / 8).to_le_bytes()[usize::from(index % 8)];
                    }
                }
                v.set_d(d, u64::from_le_bytes(bytes));
            }
            Operation::Extract { n, m, offset } => {
                let v = &mut self.state.vfp;
                let read = |reg| read_vector(v, reg, regs);
                let result = if offset == 0 {
                    read(n)
                } else {
                    let shift = offset * 8;
                    (read(n) >> shift) | (read(m) << (u32::from(regs) * 64 - shift))
                };
                write_vector(v, d, regs, result);
            }
            Operation::Duplicate { rt, size } => {
                let value = lane::replicate(u64::from(self.reg(rt)), size);
                for i in d..d + regs {
                    self.state.vfp.set_d(i, value);
                }
            }
            Operation::Scalar {
                rt,
                size,
                index,
                to_core,
                unsigned,
            } => {
                let old = u128::from(self.state.vfp.d(d));
                if to_core {
                    let value = lane::elem(old, size, index);
                    self.set_reg(
                        rt,
                        if unsigned {
                            value as u32
                        } else {
                            lane::sext(value, size) as u32
                        },
                    );
                } else {
                    let value = lane::set_elem(old, size, index, u64::from(self.reg(rt)));
                    self.state.vfp.set_d(d, value as u64);
                }
            }
            Operation::Immediate { op, value } => {
                for i in d..d + regs {
                    let old = self.state.vfp.d(i);
                    self.state.vfp.set_d(
                        i,
                        match op {
                            Immediate::Move => value,
                            Immediate::Or => old | value,
                            Immediate::Clear => old & !value,
                        },
                    );
                }
            }
            Operation::Register {
                op,
                n,
                m,
                size,
                scalar,
            } => {
                let v = &mut self.state.vfp;
                let fixed = scalar.map(|index| scalar_lanes(v, m, size, index));
                let mut saturated = false;
                for i in 0..regs {
                    let second = fixed.unwrap_or_else(|| v.d(m + i));
                    let (value, q) = op.apply(size, v.d(d + i), v.d(n + i), second);
                    v.set_d(d + i, value);
                    saturated |= q;
                }
                self.saturated(saturated);
            }
            Operation::Float { op, n, m, scalar } => {
                let v = &mut self.state.vfp;
                let fixed = scalar.map(|index| scalar_lanes(v, m, 2, index));
                let mut flags = Flags::NONE;
                for i in 0..regs {
                    let second = fixed.unwrap_or_else(|| v.d(m + i));
                    let (old, first) = (v.d(d + i), v.d(n + i));
                    let value = words(|k| {
                        let (x, f) = op.apply(lane32(old, k), lane32(first, k), lane32(second, k));
                        flags |= f;
                        x
                    });
                    v.set_d(d + i, value);
                }
                v.accumulate(flags);
            }
            Operation::FloatPair { op, n, m } => {
                // A8.8.363: adjacent lanes of Dn, then of Dm.
                let v = &mut self.state.vfp;
                let sources = [v.d(n), v.d(m)];
                let mut flags = Flags::NONE;
                let value = words(|k| {
                    let source = sources[k as usize];
                    let (x, f) = op.apply(0, lane32(source, 0), lane32(source, 1));
                    flags |= f;
                    x
                });
                v.set_d(d, value);
                v.accumulate(flags);
            }
            Operation::FloatUnary { op, m } => {
                let v = &mut self.state.vfp;
                let mut flags = Flags::NONE;
                for i in 0..regs {
                    let source = v.d(m + i);
                    let value = words(|k| {
                        let (x, f) = op.apply(lane32(source, k));
                        flags |= f;
                        x
                    });
                    v.set_d(d + i, value);
                }
                v.accumulate(flags);
            }
            Operation::Shift {
                op,
                m,
                size,
                amount,
            } => {
                let v = &mut self.state.vfp;
                let mut saturated = false;
                for i in 0..regs {
                    let (old, source) = (u128::from(v.d(d + i)), u128::from(v.d(m + i)));
                    let mut result = 0;
                    for k in 0..(8 >> size) {
                        let elem = |x| lane::elem(x, size, k);
                        let (value, q) = op.apply(size, amount, elem(old), elem(source));
                        result = lane::set_elem(result, size, k, value);
                        saturated |= q;
                    }
                    v.set_d(d + i, result as u64);
                }
                self.saturated(saturated);
            }
            Operation::Long {
                op,
                n,
                m,
                size,
                unsigned,
                scalar,
            } => {
                let v = &mut self.state.vfp;
                let second = match scalar {
                    Some(index) => scalar_lanes(v, m, size, index),
                    None => v.d(m),
                };
                let (old, first) = (read_vector(v, d, 2), u128::from(v.d(n)));
                let (mut result, mut saturated) = (0, false);
                for k in 0..(8 >> size) {
                    let (value, q) = op.apply(
                        size,
                        unsigned,
                        lane::elem(old, size + 1, k),
                        lane::elem(first, size, k),
                        lane::elem(u128::from(second), size, k),
                    );
                    result = lane::set_elem(result, size + 1, k, value);
                    saturated |= q;
                }
                write_vector(v, d, 2, result);
                self.saturated(saturated);
            }
            Operation::Wide {
                n,
                m,
                size,
                unsigned,
                subtract,
            } => {
                let v = &mut self.state.vfp;
                let (first, second) = (read_vector(v, n, 2), u128::from(v.d(m)));
                let mut result = 0;
                for k in 0..(8 >> size) {
                    let narrow = lane::elem(second, size, k);
                    let extended = lane::value_of(narrow, size, !unsigned) as u64;
                    let wide = lane::elem(first, size + 1, k);
                    let value = if subtract {
                        lane::sub(size + 1, wide, extended)
                    } else {
                        lane::add(size + 1, wide, extended)
                    };
                    result = lane::set_elem(result, size + 1, k, value);
                }
                write_vector(v, d, 2, result);
            }
            Operation::High {
                n,
                m,
                size,
                round,
                subtract,
            } => {
                let v = &mut self.state.vfp;
                let (first, second) = (read_vector(v, n, 2), read_vector(v, m, 2));
                let mut result = 0;
                for k in 0..(8 >> size) {
                    let elem = |x| lane::elem(x, size + 1, k);
                    let value = lane::add_narrow(size, elem(first), elem(second), round, subtract);
                    result = lane::set_elem(result, size, k, value);
                }
                v.set_d(d, result as u64);
            }
            Operation::Unary { op, m, size } => {
                let v = &mut self.state.vfp;
                let mut saturated = false;
                for i in 0..regs {
                    let source = u128::from(v.d(m + i));
                    let mut result = 0;
                    for k in 0..(8 >> size) {
                        let (value, q) = op.apply(size, lane::elem(source, size, k));
                        result = lane::set_elem(result, size, k, value);
                        saturated |= q;
                    }
                    v.set_d(d + i, result as u64);
                }
                self.saturated(saturated);
            }
            Operation::PairLong {
                m,
                size,
                unsigned,
                accumulate,
            } => {
                // A8.8.359 and A8.8.361: each double-width lane takes
                // the sum of two adjacent source lanes.
                let v = &mut self.state.vfp;
                for i in 0..regs {
                    let (old, source) = (u128::from(v.d(d + i)), u128::from(v.d(m + i)));
                    let mut result = 0;
                    for k in 0..(4 >> size) {
                        let value = |index| {
                            lane::value_of(lane::elem(source, size, index), size, !unsigned)
                        };
                        let sum = (value(2 * k) + value(2 * k + 1)) as u64;
                        let sum = if accumulate {
                            sum.wrapping_add(lane::elem(old, size + 1, k))
                        } else {
                            sum
                        };
                        result = lane::set_elem(result, size + 1, k, sum);
                    }
                    v.set_d(d + i, result as u64);
                }
            }
            Operation::Half { m, widen } => {
                let v = &mut self.state.vfp;
                let ahp = v.fpscr & fpscr::AHP != 0;
                let env = fp::standard();
                let mut flags = Flags::NONE;
                if widen {
                    let source = u128::from(v.d(m));
                    let mut result = 0;
                    for k in 0..4 {
                        let half = lane::elem(source, 1, k) as u16;
                        let (value, f) = vfp::half_to_single(half, ahp, env);
                        result = lane::set_elem(result, 2, k, u64::from(value));
                        flags |= f;
                    }
                    write_vector(v, d, 2, result);
                } else {
                    let source = read_vector(v, m, 2);
                    let mut result = 0;
                    for k in 0..4 {
                        let single = lane::elem(source, 2, k) as u32;
                        let (value, f) = vfp::single_to_half(single, ahp, env);
                        result = lane::set_elem(result, 1, k, u64::from(value));
                        flags |= f;
                    }
                    v.set_d(d, result as u64);
                }
                v.accumulate(flags);
            }
            Operation::Memory(memory) => {
                // To an observer the whole-register forms are a record for
                // each register's width of memory, and the single-lane and
                // replicating forms a record an element
                // (`core::exec::observe`).
                if self.observe.is_some() {
                    let cut = match memory.transfer {
                        Transfer::Interleaved { .. } | Transfer::Multiple => 8,
                        Transfer::Lane { .. } | Transfer::All { .. } => 1 << memory.size.min(2),
                    };
                    return self.observe_group(cut, |exec| exec.neon_memory(memory, d, regs));
                }
                return self.neon_memory(memory, d, regs);
            }
        }
        Ok(())
    }

    /// Record cumulative saturation in `FPSCR.QC`.
    fn saturated(&mut self, any: bool) {
        if any {
            self.state.vfp.fpscr |= fpscr::QC;
        }
    }

    fn neon_memory(&mut self, memory: Memory, d: u8, regs: u8) -> Ex {
        let Memory {
            load,
            rn,
            rm,
            size,
            alignment,
            transfer,
        } = memory;
        let base = self.reg(rn);
        Self::require_alignment(
            base,
            alignment,
            if load {
                AccessKind::Read
            } else {
                AccessKind::Write
            },
        )?;
        let width = match size {
            0 => Width::U8,
            1 => Width::U16,
            _ => Width::U32,
        };
        let privileged = self.privileged();
        if let Transfer::Interleaved { count, inc } = transfer {
            // Members of each structure are adjacent in memory and go to
            // the same lane of registers `inc` apart. A load updates no
            // register until every element has been read.
            let mut values = [0u128; 8];
            let mut address = base;
            for r in 0..regs {
                for k in 0..count {
                    values[usize::from(k * regs + r)] =
                        u128::from(self.state.vfp.d(d + k * inc + r));
                }
                for e in 0..(8 >> size) {
                    for k in 0..count {
                        let value = &mut values[usize::from(k * regs + r)];
                        if load {
                            let x = self.load_unaligned(address, width, privileged)?;
                            *value = lane::set_elem(*value, size, e, u64::from(x));
                        } else {
                            let x = lane::elem(*value, size, e) as u32;
                            self.store_unaligned(address, width, x, privileged)?;
                        }
                        address = address.wrapping_add(1 << size);
                    }
                }
            }
            if load {
                for r in 0..regs {
                    for k in 0..count {
                        let value = values[usize::from(k * regs + r)] as u64;
                        self.state.vfp.set_d(d + k * inc + r, value);
                    }
                }
            }
        }
        for i in 0..regs {
            let address = base.wrapping_add(u32::from(i) << size);
            match transfer {
                Transfer::Interleaved { .. } => {}
                Transfer::Multiple => {
                    self.neon_transfer_d(load, d + i, base.wrapping_add(u32::from(i) * 8), size)?
                }
                Transfer::Lane { stride, index } => {
                    let reg = d + i * stride;
                    let old = u128::from(self.state.vfp.d(reg));
                    if load {
                        let x = self.load_unaligned(address, width, privileged)?;
                        let value = lane::set_elem(old, size, index, u64::from(x));
                        self.state.vfp.set_d(reg, value as u64);
                    } else {
                        self.store_unaligned(
                            address,
                            width,
                            lane::elem(old, size, index) as u32,
                            privileged,
                        )?;
                    }
                }
                Transfer::All { stride } => {
                    let x = self.load_unaligned(address, width, privileged)?;
                    let value = lane::replicate(u64::from(x), size);
                    self.state.vfp.set_d(d + i * stride, value);
                    if regs == 1 && stride == 2 {
                        self.state.vfp.set_d(d + 1, value);
                    }
                }
            }
        }
        if rm != 15 {
            let delta = match (rm, transfer) {
                (13, Transfer::Multiple) => u32::from(regs) * 8,
                (13, Transfer::Interleaved { count, .. }) => u32::from(regs * count) * 8,
                (13, _) => u32::from(regs) << size,
                _ => self.reg(rm),
            };
            self.set_reg(rn, base.wrapping_add(delta));
        }
        if load {
            self.cycle(1);
        }
        Ok(())
    }

    /// Each element uses the CPU's ordinary MemU path. A 64-bit element
    /// uses two words in the current data byte order (including SETEND).
    fn neon_transfer_d(&mut self, load: bool, d: u8, base: u32, size: u32) -> Ex {
        let width = match size {
            0 => Width::U8,
            1 => Width::U16,
            _ => Width::U32,
        };
        let big = (self.cfg.endian == Endian::Big) != self.data_big_endian();
        let privileged = self.privileged();
        let part = size.min(2);
        let mut value = u128::from(self.state.vfp.d(d));
        for i in 0..(8 >> part) {
            let address = base.wrapping_add(i << part);
            let index = if size == 3 && big { i ^ 1 } else { i };
            if load {
                let x = self.load_unaligned(address, width, privileged)?;
                value = lane::set_elem(value, part, index, u64::from(x));
            } else {
                self.store_unaligned(
                    address,
                    width,
                    lane::elem(value, part, index) as u32,
                    privileged,
                )?;
            }
        }
        if load {
            self.state.vfp.set_d(d, value as u64);
        }
        Ok(())
    }
}
