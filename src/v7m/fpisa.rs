//! The FPv4-SP / FPv5-SP / FPv5-DP encodings, described once.
//!
//! Same rule as [`super::isa`], for the same reason (CLAUDE.md, "CPU cores"):
//! one description serves the interpreter and the disassembler, so the two
//! cannot drift. [`decode`] turns a thirty-two-bit T32 coprocessor encoding
//! into an [`FpInsn`], and [`FpInsn`]'s [`fmt::Display`] is the disassembler
//! for the same value. Nothing re-reads the raw encoding.
//!
//! # Where these live in the T32 map
//!
//! Three windows of the coprocessor space, all of which A5.3's tables already
//! route to "Coprocessor, Advanced SIMD, and Floating-point instructions":
//!
//! | First halfword | Group |
//! | --- | --- |
//! | `0xEE__` | data processing, and the 8/16/32-bit core-register transfers |
//! | `0xEC__`, `0xED__` | extension-register load/store, and the 64-bit transfers |
//! | `0xFE__` | the FPv5 additions, which are unconditional |
//!
//! The `coproc` field (bits 11:8 of the second halfword) is `0b1010` for
//! single precision and `0b1011` for double — the `sz` bit of each
//! data-processing encoding is its low bit. Both decode here whatever the
//! part: [`FpInsn::needs_dp`] marks double-precision *arithmetic*, and the
//! interpreter turns it into UNDEFINED on an FPv4-SP or FPv5-SP part, because
//! a double-precision operation on such a part is exactly that. An FPv5-DP
//! part (a Cortex-M7 built with the double-precision FPU) executes it.
//!
//! The `0b1011` **data movement** is another matter. An FPv4-SP-D16 or
//! FPv5-SP-D16 unit still has `D0`–`D15`, as views of the pairs `S2n`/`S2n+1`,
//! and the instructions that only move bits through them are present:
//! `VLDR`/`VSTR` of a doubleword, `VLDM`/`VSTM`/`VPUSH`/`VPOP` of a D-register
//! list, `VMOV` between two core registers and a doubleword, and the 32-bit
//! scalar `VMOV Dd[x], Rt` / `VMOV Rt, Dn[x]` (DDI 0403E
//! A6.4, "Floating-point register transfers", and A7.7's entries for each,
//! where the `.64` forms carry no double-precision requirement). Compilers use
//! them freely on single-precision parts — GCC copies an eight-byte struct
//! through `d7`, and an RTOS saves `{d8-d15}` — so they decode here, mapped
//! onto the single-precision register file. D-register numbers are `D:Vd`,
//! with `D` as the *top* bit, the other way round from an S register; a
//! number above fifteen does not exist on a `-D16` unit and is UNDEFINED.
//!
//! # Sources
//!
//! *ARMv7-M Architecture Reference Manual*, ARM DDI 0403E: A6.4 (the
//! floating-point encoding tables), A7.5 (the data-processing sub-table) and
//! A7.7's alphabetical list for each instruction's field layout. The FPv5
//! group (`VSEL`, `VMAXNM`/`VMINNM`, `VCVTA/N/P/M`, `VRINT*`) is the Armv8-M /
//! FPv5 addition, encoded in the unconditional `0b1111 1110` window. No
//! emulator source of any licence was consulted (`ROADMAP.md` §1).

use ::core::fmt;

use super::fp::S_NAMES;
use super::isa::{Cond, RegName, bit, field};

// ---------------------------------------------------------------------------
// The decoded form
// ---------------------------------------------------------------------------

/// A two-operand floating-point data-processing operation, `Sd = Sn op Sm`.
///
/// The four multiply-accumulates in the middle are **chained**, not fused:
/// DDI 0403E writes `VMLA` as `FPAdd(Sd, FPMul(Sn, Sm))`, two roundings, and
/// only the `VF*` four go through `FPMulAdd`. Collapsing them would change the
/// last bit of a great many results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataOp {
    /// `VMLA`: `Sd = Sd + Sn × Sm`, rounded twice.
    Mla,
    /// `VMLS`: `Sd = Sd − Sn × Sm`, rounded twice.
    Mls,
    /// `VNMLA`: `Sd = −Sd − Sn × Sm`.
    Nmla,
    /// `VNMLS`: `Sd = −Sd + Sn × Sm`.
    Nmls,
    /// `VMUL`.
    Mul,
    /// `VNMUL`: `Sd = −(Sn × Sm)`.
    Nmul,
    /// `VADD`.
    Add,
    /// `VSUB`.
    Sub,
    /// `VDIV`.
    Div,
    /// `VFMA`: `Sd = Sd + Sn × Sm`, fused, rounded once.
    Fma,
    /// `VFMS`: `Sd = Sd − Sn × Sm`, fused.
    Fms,
    /// `VFNMA`: `Sd = −Sd − Sn × Sm`, fused.
    Fnma,
    /// `VFNMS`: `Sd = −Sd + Sn × Sm`, fused.
    Fnms,
    /// `VMAXNM` (FPv5).
    Maxnm,
    /// `VMINNM` (FPv5).
    Minnm,
}

impl DataOp {
    /// The mnemonic, without the `.F32`.
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            DataOp::Mla => "VMLA",
            DataOp::Mls => "VMLS",
            DataOp::Nmla => "VNMLA",
            DataOp::Nmls => "VNMLS",
            DataOp::Mul => "VMUL",
            DataOp::Nmul => "VNMUL",
            DataOp::Add => "VADD",
            DataOp::Sub => "VSUB",
            DataOp::Div => "VDIV",
            DataOp::Fma => "VFMA",
            DataOp::Fms => "VFMS",
            DataOp::Fnma => "VFNMA",
            DataOp::Fnms => "VFNMS",
            DataOp::Maxnm => "VMAXNM",
            DataOp::Minnm => "VMINNM",
        }
    }

    /// Whether the operation is one of the FPv5 additions, which an FPv4-SP
    /// part must reject as UNDEFINED.
    #[must_use]
    pub const fn is_v5(self) -> bool {
        matches!(self, DataOp::Maxnm | DataOp::Minnm)
    }
}

/// A one-operand data-processing operation, `Sd = op Sm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// `VMOV Sd, Sm`.
    Mov,
    /// `VABS`.
    Abs,
    /// `VNEG`.
    Neg,
    /// `VSQRT`.
    Sqrt,
    /// `VRINTR` — round to integral in the `FPSCR` mode, inexact not raised
    /// (FPv5).
    RintR,
    /// `VRINTZ` — round toward zero (FPv5).
    RintZ,
    /// `VRINTX` — the `FPSCR` mode, and the one form that *does* raise
    /// inexact (FPv5).
    RintX,
}

impl UnaryOp {
    /// The mnemonic, without the `.F32`.
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            UnaryOp::Mov => "VMOV",
            UnaryOp::Abs => "VABS",
            UnaryOp::Neg => "VNEG",
            UnaryOp::Sqrt => "VSQRT",
            UnaryOp::RintR => "VRINTR",
            UnaryOp::RintZ => "VRINTZ",
            UnaryOp::RintX => "VRINTX",
        }
    }

    /// Whether the operation is one of the FPv5 additions.
    #[must_use]
    pub const fn is_v5(self) -> bool {
        matches!(self, UnaryOp::RintR | UnaryOp::RintZ | UnaryOp::RintX)
    }
}

/// The explicit rounding mode the FPv5 `VRINTA/N/P/M` and `VCVTA/N/P/M`
/// carry in their `RM` field, which overrides `FPSCR.RMode` for that one
/// instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoundMode {
    /// `A` — ties away from zero.
    Away,
    /// `N` — ties to even.
    Nearest,
    /// `P` — toward `+∞`.
    Plus,
    /// `M` — toward `−∞`.
    Minus,
}

impl RoundMode {
    /// Decode the two-bit `RM` field: `00` A, `01` N, `10` P, `11` M.
    #[must_use]
    pub const fn from_rm(rm: u32) -> RoundMode {
        match rm & 3 {
            0b00 => RoundMode::Away,
            0b01 => RoundMode::Nearest,
            0b10 => RoundMode::Plus,
            _ => RoundMode::Minus,
        }
    }

    /// The letter the mnemonic ends with.
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            RoundMode::Away => "A",
            RoundMode::Nearest => "N",
            RoundMode::Plus => "P",
            RoundMode::Minus => "M",
        }
    }

    /// The [`crate::float::Round`] it names.
    #[must_use]
    pub const fn round(self) -> crate::float::Round {
        match self {
            RoundMode::Away => crate::float::Round::TiesAway,
            RoundMode::Nearest => crate::float::Round::TiesEven,
            RoundMode::Plus => crate::float::Round::TowardPositive,
            RoundMode::Minus => crate::float::Round::TowardNegative,
        }
    }
}

/// One decoded floating-point instruction.
///
/// Every register number is a **single-precision** number, `0..=31`: the
/// encodings spell `Vd:D` and this is that already assembled, so nothing
/// downstream has to remember which half of the number lives where. A
/// double-precision operand is named by the low single of its pair — `Dk` is
/// `2k` — which is how the doubleword transfers have always been carried, and
/// the `double` field says which operands are doubles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpInsn {
    /// `Sd = Sn op Sm`, or an accumulate into `Sd`.
    Data {
        /// Which operation.
        op: DataOp,
        /// Destination and, for the accumulates, one source.
        d: u8,
        /// First multiplicand or addend.
        n: u8,
        /// Second source.
        m: u8,
        /// `.F64`: all three are doubles.
        double: bool,
    },
    /// `Sd = op Sm`.
    Unary {
        /// Which operation.
        op: UnaryOp,
        /// Destination.
        d: u8,
        /// Source.
        m: u8,
        /// `.F64`: both are doubles.
        double: bool,
    },
    /// `VMOV Sd, #imm` — the already-expanded `VFPExpandImm` value.
    MovImm {
        /// Destination.
        d: u8,
        /// The bit pattern: a single in the low 32 bits, or a double.
        imm: u64,
        /// `.F64`: the destination is a double and `imm` is one.
        double: bool,
    },
    /// `VCMP` / `VCMPE`, against `Sm` or against `+0.0`.
    Cmp {
        /// The left operand.
        d: u8,
        /// The right operand, ignored when `with_zero`.
        m: u8,
        /// The `VCMP Sd, #0.0` form.
        with_zero: bool,
        /// `VCMPE`: a quiet NaN raises invalid too.
        signal_all: bool,
        /// `.F64`: both operands are doubles.
        double: bool,
    },
    /// `VCVT`/`VCVTR` between a float and a 32-bit integer. The integer is
    /// always in an `S` register.
    CvtInt {
        /// Destination: the integer's `S` register when `to_int`, else the
        /// float's.
        d: u8,
        /// Source: the float when `to_int`, else the integer's `S` register.
        m: u8,
        /// Float to integer rather than integer to float.
        to_int: bool,
        /// Signed rather than unsigned.
        signed: bool,
        /// Round toward zero regardless of `FPSCR.RMode` — `VCVT` rather than
        /// `VCVTR`. Only meaningful when `to_int`.
        round_zero: bool,
        /// The float is a double.
        double: bool,
    },
    /// `VCVTA/N/P/M.S32.F32` and friends (FPv5): float to integer at a
    /// rounding mode the instruction names. The integer goes to `Sd`.
    CvtMode {
        /// Which mode.
        mode: RoundMode,
        /// Destination, always an `S` register.
        d: u8,
        /// Source.
        m: u8,
        /// Signed rather than unsigned.
        signed: bool,
        /// The source is a double.
        double: bool,
    },
    /// `VRINTA/N/P/M` (FPv5): round to integral at a named mode, staying in
    /// the floating-point format.
    RintMode {
        /// Which mode.
        mode: RoundMode,
        /// Destination.
        d: u8,
        /// Source.
        m: u8,
        /// `.F64`: both are doubles.
        double: bool,
    },
    /// `VCVT` between a float and a fixed-point value, both in `Sd` (or
    /// `Dd`, whose low bits hold the fixed-point value).
    CvtFixed {
        /// Source and destination.
        d: u8,
        /// Float to fixed rather than fixed to float.
        to_fixed: bool,
        /// Unsigned rather than signed.
        unsigned: bool,
        /// A 32-bit container rather than a 16-bit one.
        wide: bool,
        /// How many fraction bits.
        frac: u8,
        /// The register is a double.
        double: bool,
    },
    /// `VCVTB`/`VCVTT` between a single and a half in half of `Sd`/`Sm`.
    CvtHalf {
        /// Destination.
        d: u8,
        /// Source.
        m: u8,
        /// Single to half rather than half to single.
        to_half: bool,
        /// The top halfword rather than the bottom.
        top: bool,
    },
    /// `VCVT.F64.F32 Dd, Sm` or `VCVT.F32.F64 Sd, Dm`: between the two
    /// precisions. Double precision only.
    CvtPrec {
        /// Destination: a double when `to_double`, else a single.
        d: u8,
        /// Source: a single when `to_double`, else a double.
        m: u8,
        /// Single to double rather than double to single.
        to_double: bool,
    },
    /// `VSEL<cc>.F32 Sd, Sn, Sm` (FPv5): `Sd = cond ? Sn : Sm`, from the
    /// *integer* condition flags in `APSR`.
    Sel {
        /// The condition the `cc` field names.
        cond: Cond,
        /// Destination.
        d: u8,
        /// Taken when the condition passes.
        n: u8,
        /// Taken when it does not.
        m: u8,
        /// `.F64`: all three are doubles.
        double: bool,
    },
    /// `VMOV` between a core register and a single-precision register.
    MovCore {
        /// Core to floating-point rather than the other way.
        to_fp: bool,
        /// The core register.
        rt: u8,
        /// The single-precision register.
        n: u8,
        /// Written as a scalar, `VMOV.32 Dk[x], Rt` / `VMOV.32 Rt, Dk[x]`:
        /// the same word, `S(2k+x)`, named as half of a doubleword.
        scalar: bool,
    },
    /// `VMOV` between two core registers and two consecutive singles.
    MovCore2 {
        /// Core to floating-point rather than the other way.
        to_fp: bool,
        /// The core register paired with `Sm`.
        rt: u8,
        /// The core register paired with `Sm+1`.
        rt2: u8,
        /// The first single-precision register.
        m: u8,
        /// The doubleword form, `VMOV Dm, Rt, Rt2`: the same two words, named
        /// as `D(m/2)`.
        double: bool,
    },
    /// `VMRS`/`VMSR`.
    Sys {
        /// Floating-point to core rather than core to floating-point.
        to_core: bool,
        /// The core register; fifteen with `FPSCR` is `APSR_nzcv`.
        rt: u8,
        /// The four-bit `reg` field: `0` `FPSID`, `1` `FPSCR`, `5` `MVFR2`,
        /// `6` `MVFR1`, `7` `MVFR0`.
        reg: u8,
    },
    /// `VLDR`/`VSTR`.
    Mem {
        /// A load rather than a store.
        load: bool,
        /// The floating-point register.
        d: u8,
        /// The base register; fifteen is the literal form.
        rn: u8,
        /// The byte offset, already multiplied by four.
        imm: u32,
        /// Add the offset rather than subtract it.
        add: bool,
        /// `VLDR.64`/`VSTR.64`: two words, into `Sd` and `Sd+1` — which is
        /// `D(d/2)`.
        double: bool,
    },
    /// `VLDM`/`VSTM`, and their `VPOP`/`VPUSH` spellings.
    Multi {
        /// A load rather than a store.
        load: bool,
        /// The first floating-point register.
        d: u8,
        /// The base register.
        rn: u8,
        /// How many registers, which is the `imm8` field.
        count: u8,
        /// Increment rather than decrement.
        add: bool,
        /// Write the updated base back.
        writeback: bool,
        /// The register list was written as doublewords. `d` and `count`
        /// are still in single-precision registers (words); this only
        /// changes how the list is spelled.
        double: bool,
    },
}

impl FpInsn {
    /// Whether this encoding needs the FPv5 instruction group.
    ///
    /// An FPv4-SP part must take an UNDEFINED UsageFault on one of these
    /// rather than executing it: that is how firmware probes for FPv5
    /// (`ROADMAP.md` §6.1.1).
    #[must_use]
    pub const fn needs_v5(self) -> bool {
        match self {
            FpInsn::Data { op, .. } => op.is_v5(),
            FpInsn::Unary { op, .. } => op.is_v5(),
            FpInsn::CvtMode { .. } | FpInsn::RintMode { .. } | FpInsn::Sel { .. } => true,
            _ => false,
        }
    }

    /// Whether this encoding is double-precision *arithmetic*, which a
    /// single-precision part must reject as UNDEFINED.
    ///
    /// The doubleword data movement — `VLDR`/`VSTR.64`, a D-register
    /// `VLDM`/`VSTM`, `VMOV Dm, Rt, Rt2` and the scalar `VMOV`s — is not: a
    /// single-precision unit has `D0`–`D15` as views of its singles and moves
    /// them (DDI 0403E A6.4).
    #[must_use]
    pub const fn needs_dp(self) -> bool {
        match self {
            FpInsn::Data { double, .. }
            | FpInsn::Unary { double, .. }
            | FpInsn::MovImm { double, .. }
            | FpInsn::Cmp { double, .. }
            | FpInsn::CvtInt { double, .. }
            | FpInsn::CvtMode { double, .. }
            | FpInsn::RintMode { double, .. }
            | FpInsn::CvtFixed { double, .. }
            | FpInsn::Sel { double, .. } => double,
            FpInsn::CvtPrec { .. } => true,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

/// The `coproc` value that means single precision.
const CP_SINGLE: u32 = 0b1010;

/// The `coproc` value that means double precision.
const CP_DOUBLE: u32 = 0b1011;

/// Decode a thirty-two-bit coprocessor encoding as a floating-point
/// instruction, or `None` if it is not one this core implements.
///
/// `None` is not "undefined": the caller still has an [`super::isa::Insn::Coproc`]
/// and decides between `UFSR.NOCP` and `UFSR.UNDEFINSTR` from the
/// configuration, which is a runtime fact this function does not have. For
/// the same reason a double-precision encoding decodes whatever the part:
/// [`FpInsn::needs_dp`] is how the interpreter tells a single-precision part
/// to refuse it.
#[must_use]
pub fn decode(hw1: u16, hw2: u16) -> Option<FpInsn> {
    let w = (u32::from(hw1) << 16) | u32::from(hw2);
    let coproc = field(w, 11, 8);
    if coproc != CP_SINGLE && coproc != CP_DOUBLE {
        return None;
    }
    let dp = coproc == CP_DOUBLE;
    match field(w, 31, 24) {
        0xee => {
            if bit(w, 4) {
                if dp {
                    decode_scalar(w)
                } else {
                    decode_transfer(w)
                }
            } else {
                decode_data(w, dp)
            }
        }
        0xec | 0xed if dp => decode_load_store_double(w),
        0xec | 0xed => decode_load_store(w),
        0xfe => decode_v5(w, dp),
        _ => None,
    }
}

/// `Sd`, assembled from `Vd:D`.
const fn rd(w: u32) -> u8 {
    ((field(w, 15, 12) << 1) | ((w >> 22) & 1)) as u8
}

/// `Sn`, assembled from `Vn:N`.
const fn rn(w: u32) -> u8 {
    ((field(w, 19, 16) << 1) | ((w >> 7) & 1)) as u8
}

/// `Sm`, assembled from `Vm:M`.
const fn rm(w: u32) -> u8 {
    ((field(w, 3, 0) << 1) | ((w >> 5) & 1)) as u8
}

/// A doubleword register number, `top:low` — the one-bit field is the *top*
/// bit, the other way round from an `S` register — returned as the number of
/// its low single. `D16` and up do not exist on a `-D16` unit, so naming one
/// is UNDEFINED and gives `None`.
const fn dreg(top: bool, low: u32) -> Option<u8> {
    if top { None } else { Some((low * 2) as u8) }
}

/// `Dd`, from `D:Vd`.
const fn dd(w: u32) -> Option<u8> {
    dreg(bit(w, 22), field(w, 15, 12))
}

/// `Dn`, from `N:Vn`.
const fn dn(w: u32) -> Option<u8> {
    dreg(bit(w, 7), field(w, 19, 16))
}

/// `Dm`, from `M:Vm`.
const fn dm(w: u32) -> Option<u8> {
    dreg(bit(w, 5), field(w, 3, 0))
}

/// The destination at the instruction's precision.
const fn d_at(w: u32, dp: bool) -> Option<u8> {
    if dp { dd(w) } else { Some(rd(w)) }
}

/// The first source at the instruction's precision.
const fn n_at(w: u32, dp: bool) -> Option<u8> {
    if dp { dn(w) } else { Some(rn(w)) }
}

/// The second source at the instruction's precision.
const fn m_at(w: u32, dp: bool) -> Option<u8> {
    if dp { dm(w) } else { Some(rm(w)) }
}

/// A7.5's floating-point data-processing table.
///
/// `opc1` is bits 23:20 with bit 22 masked out, because bit 22 is the `D` half
/// of the destination register and never selects an operation — the manual
/// writes those rows as `0x00`, `1x11` and so on for exactly that reason.
/// `dp` is the `sz` bit, bit 8, which is the low bit of `coproc`.
fn decode_data(w: u32, dp: bool) -> Option<FpInsn> {
    let opc1 = field(w, 23, 20) & 0b1011;
    let opc3_low = bit(w, 6);
    let op = match (opc1, opc3_low) {
        (0b0000, false) => DataOp::Mla,
        (0b0000, true) => DataOp::Mls,
        (0b0001, false) => DataOp::Nmls,
        (0b0001, true) => DataOp::Nmla,
        (0b0010, false) => DataOp::Mul,
        (0b0010, true) => DataOp::Nmul,
        (0b0011, false) => DataOp::Add,
        (0b0011, true) => DataOp::Sub,
        (0b1000, false) => DataOp::Div,
        (0b1001, false) => DataOp::Fnms,
        (0b1001, true) => DataOp::Fnma,
        (0b1010, false) => DataOp::Fma,
        (0b1010, true) => DataOp::Fms,
        (0b1011, false) => {
            // `VMOV (immediate)`: the four-bit halves are not adjacent.
            let imm8 = ((field(w, 19, 16) << 4) | field(w, 3, 0)) as u8;
            let imm = if dp {
                super::fp::expand_imm64(imm8)
            } else {
                super::fp::expand_imm(imm8) as u64
            };
            return Some(FpInsn::MovImm {
                d: d_at(w, dp)?,
                imm,
                double: dp,
            });
        }
        (0b1011, true) => return decode_data_other(w, dp),
        _ => return None,
    };
    Some(FpInsn::Data {
        op,
        d: d_at(w, dp)?,
        n: n_at(w, dp)?,
        m: m_at(w, dp)?,
        double: dp,
    })
}

/// The `opc1 == 1x11`, `opc3<0> == 1` sub-table, selected by `opc2`.
///
/// Three rows mix the precisions, and each names its registers the way its
/// own operands are sized (DDI 0403E A7.7, the `VCVT` entries): the
/// conversion between single and double takes one of each, and the integer
/// side of a float/integer conversion is always an `S` register.
fn decode_data_other(w: u32, dp: bool) -> Option<FpInsn> {
    let opc2 = field(w, 19, 16);
    let opc3_high = bit(w, 7);
    let unary = |op| {
        Some(FpInsn::Unary {
            op,
            d: d_at(w, dp)?,
            m: m_at(w, dp)?,
            double: dp,
        })
    };
    match opc2 {
        0b0000 if !opc3_high => unary(UnaryOp::Mov),
        0b0000 => unary(UnaryOp::Abs),
        0b0001 if !opc3_high => unary(UnaryOp::Neg),
        0b0001 => unary(UnaryOp::Sqrt),
        // `VCVTB`/`VCVTT`: bit 16 picks the direction, bit 7 the halfword.
        // Single precision only on ARMv7-M; the `.F64` forms are Armv8's.
        0b0010 | 0b0011 if dp => None,
        0b0010 | 0b0011 => Some(FpInsn::CvtHalf {
            d: rd(w),
            m: rm(w),
            to_half: bit(w, 16),
            top: opc3_high,
        }),
        0b0100 | 0b0101 => {
            let with_zero = opc2 == 0b0101;
            Some(FpInsn::Cmp {
                d: d_at(w, dp)?,
                // The `#0.0` form has no second register, so an `M` bit
                // there names nothing to refuse.
                m: if with_zero { 0 } else { m_at(w, dp)? },
                with_zero,
                signal_all: opc3_high,
                double: dp,
            })
        }
        0b0110 if !opc3_high => unary(UnaryOp::RintR),
        0b0110 => unary(UnaryOp::RintZ),
        0b0111 if !opc3_high => unary(UnaryOp::RintX),
        // `VCVT` between the precisions: `sz == 0` is `VCVT.F64.F32 Dd, Sm`
        // and `sz == 1` is `VCVT.F32.F64 Sd, Dm` — the destination is always
        // the *other* size.
        0b0111 => Some(FpInsn::CvtPrec {
            d: d_at(w, !dp)?,
            m: m_at(w, dp)?,
            to_double: !dp,
        }),
        // Integer to float: the integer is in `Sm` whatever the precision.
        0b1000 => Some(FpInsn::CvtInt {
            d: d_at(w, dp)?,
            m: rm(w),
            to_int: false,
            signed: opc3_high,
            round_zero: false,
            double: dp,
        }),
        // Float to integer: the result goes to `Sd` whatever the precision.
        0b1100 | 0b1101 => Some(FpInsn::CvtInt {
            d: rd(w),
            m: m_at(w, dp)?,
            to_int: true,
            signed: opc2 == 0b1101,
            round_zero: opc3_high,
            double: dp,
        }),
        // `1 op 1 U`: fixed point, with `op` in bit 18 and `U` in bit 16.
        0b1010 | 0b1011 | 0b1110 | 0b1111 => {
            let wide = opc3_high;
            let size: u32 = if wide { 32 } else { 16 };
            let imm5 = (field(w, 3, 0) << 1) | u32::from(bit(w, 5));
            // `frac_bits` below zero is UNPREDICTABLE; refusing it is the only
            // answer that cannot silently shift by a negative amount. Checked
            // rather than wrapped and compared: a sixteen-bit form's `imm5`
            // reaches thirty-one, and the subtraction overflows.
            let frac = size.checked_sub(imm5)?;
            Some(FpInsn::CvtFixed {
                d: d_at(w, dp)?,
                to_fixed: bit(w, 18),
                unsigned: bit(w, 16),
                wide,
                frac: frac as u8,
                double: dp,
            })
        }
        _ => None,
    }
}

/// The 8/16/32-bit core-register transfers (`bit 4 == 1` in the `0xEE`
/// window).
fn decode_transfer(w: u32) -> Option<FpInsn> {
    let rt = field(w, 15, 12) as u8;
    match field(w, 23, 21) {
        // `VMOV Sn, Rt` / `VMOV Rt, Sn`.
        0b000 if field(w, 6, 5) == 0 && field(w, 3, 0) == 0 => Some(FpInsn::MovCore {
            to_fp: !bit(w, 20),
            rt,
            n: rn(w),
            scalar: false,
        }),
        // `VMSR` / `VMRS`.
        0b111 => Some(FpInsn::Sys {
            to_core: bit(w, 20),
            rt,
            reg: field(w, 19, 16) as u8,
        }),
        _ => None,
    }
}

/// `VMOV.32 Dd[x], Rt` and `VMOV.32 Rt, Dn[x]`, the `coproc == 0b1011` rows of
/// the 8/16/32-bit transfers (DDI 0403E A7.7, `VMOV (ARM core register to
/// scalar)` and `VMOV (scalar to ARM core register)`).
///
/// Only the 32-bit size exists without Advanced SIMD — `opc1<1>` and
/// `opc2` must be zero — and `x` is bit 21, so `Dk[x]` is the single
/// `S(2k+x)`. These are data movement: a single-precision unit has them too.
fn decode_scalar(w: u32) -> Option<FpInsn> {
    if bit(w, 23) || bit(w, 22) || field(w, 6, 5) != 0 || field(w, 3, 0) != 0 {
        return None;
    }
    let low = dreg(bit(w, 7), field(w, 19, 16))?;
    Some(FpInsn::MovCore {
        to_fp: !bit(w, 20),
        rt: field(w, 15, 12) as u8,
        n: low + u8::from(bit(w, 21)),
        scalar: true,
    })
}
/// Extension-register load/store, and the 64-bit transfers that share the
/// `0b110` window (DDI 0403E A6.4 and A7.6).
fn decode_load_store(w: u32) -> Option<FpInsn> {
    let p = bit(w, 24);
    let u = bit(w, 23);
    let wb = bit(w, 21);
    let load = bit(w, 20);
    let base = field(w, 19, 16) as u8;
    let d = rd(w);
    let imm8 = field(w, 7, 0);

    // `VMOV` two core registers and two singles: `P:U:D:W == 0b0010`, which is
    // the one row of this window that is not a load or a store.
    if !p && !u && bit(w, 22) && !wb {
        if field(w, 7, 6) != 0 || !bit(w, 4) {
            return None;
        }
        return Some(FpInsn::MovCore2 {
            to_fp: !load,
            rt: field(w, 15, 12) as u8,
            rt2: field(w, 19, 16) as u8,
            m: rm(w),
            double: false,
        });
    }

    if p && !wb {
        // `VLDR`/`VSTR`, with the immediate already scaled.
        return Some(FpInsn::Mem {
            load,
            d,
            rn: base,
            imm: imm8 * 4,
            add: u,
            double: false,
        });
    }
    // Everything else is a multiple transfer; `imm8` is the register count.
    // Zero registers, or a list that runs past `S31`, is UNPREDICTABLE.
    let count = imm8;
    if count == 0 || u32::from(d) + count > 32 {
        return None;
    }
    match (p, u, wb) {
        // Increment after, with or without writeback.
        (false, true, _) => Some(FpInsn::Multi {
            load,
            d,
            rn: base,
            count: count as u8,
            add: true,
            writeback: wb,
            double: false,
        }),
        // Decrement before, always with writeback. `VPUSH`/`VPOP` is this
        // with `Rn == SP`.
        (true, false, true) => Some(FpInsn::Multi {
            load,
            d,
            rn: base,
            count: count as u8,
            add: false,
            writeback: true,
            double: false,
        }),
        _ => None,
    }
}

/// The `coproc == 0b1011` rows of the extension-register load/store window:
/// the same table as [`decode_load_store`], with every register a doubleword.
///
/// Each form is returned in single-precision terms — `D(n)` is `S(2n)` and
/// `S(2n+1)`, and a list of `k` doublewords is `2k` words — so the interpreter
/// runs it through the single-precision paths, and `double` only changes how a
/// listing spells it.
fn decode_load_store_double(w: u32) -> Option<FpInsn> {
    let p = bit(w, 24);
    let u = bit(w, 23);
    let wb = bit(w, 21);
    let load = bit(w, 20);
    let base = field(w, 19, 16) as u8;
    // `D:Vd`: the `D` bit is the top bit of a doubleword register number.
    let dreg = (u32::from(bit(w, 22)) << 4) | field(w, 15, 12);
    let imm8 = field(w, 7, 0);

    // `VMOV Dm, Rt, Rt2` and back: `P:U:W == 000` with bit 22 set. The
    // register is `M:Vm`, top bit first, like `Dd`.
    if !p && !u && bit(w, 22) && !wb {
        if field(w, 7, 6) != 0 || !bit(w, 4) {
            return None;
        }
        let m = (u32::from(bit(w, 5)) << 4) | field(w, 3, 0);
        if m > 15 {
            return None;
        }
        return Some(FpInsn::MovCore2 {
            to_fp: !load,
            rt: field(w, 15, 12) as u8,
            rt2: field(w, 19, 16) as u8,
            m: (m * 2) as u8,
            double: true,
        });
    }
    if dreg > 15 {
        return None;
    }
    if p && !wb {
        return Some(FpInsn::Mem {
            load,
            d: (dreg * 2) as u8,
            rn: base,
            imm: imm8 * 4,
            add: u,
            double: true,
        });
    }
    // A multiple transfer: `imm8` is twice the register count. An odd `imm8`
    // is `FLDMX`/`FSTMX`, which ARMv7-M does not have, and an empty list or one
    // that runs past `D15` is UNPREDICTABLE; all three are refused.
    if imm8 == 0 || !imm8.is_multiple_of(2) || dreg + imm8 / 2 > 16 {
        return None;
    }
    let (add, writeback) = match (p, u, wb) {
        (false, true, _) => (true, wb),
        (true, false, true) => (false, true),
        _ => return None,
    };
    Some(FpInsn::Multi {
        load,
        d: (dreg * 2) as u8,
        rn: base,
        count: imm8 as u8,
        add,
        writeback,
        double: true,
    })
}

/// The FPv5 group in the unconditional `0b1111 1110` window. `dp` is the
/// `sz` bit; `VCVTA/N/P/M` always writes an `S` register, so only its source
/// follows it.
fn decode_v5(w: u32, dp: bool) -> Option<FpInsn> {
    if !bit(w, 23) {
        // `VSEL<cc>`: `cond = cc<1> : cc<0> : (cc<1> EOR cc<0>) : 0`, which
        // spells the only four conditions the instruction has — EQ, VS, GE
        // and GT.
        if bit(w, 6) || bit(w, 4) {
            return None;
        }
        let cc = field(w, 21, 20);
        let (hi, lo) = (cc >> 1, cc & 1);
        let cond = (hi << 3) | (lo << 2) | ((hi ^ lo) << 1);
        return Some(FpInsn::Sel {
            cond: Cond(cond as u8),
            d: d_at(w, dp)?,
            n: n_at(w, dp)?,
            m: m_at(w, dp)?,
            double: dp,
        });
    }
    match field(w, 21, 20) {
        // `VMAXNM` / `VMINNM`, selected by bit 6.
        0b00 if !bit(w, 4) => Some(FpInsn::Data {
            op: if bit(w, 6) {
                DataOp::Minnm
            } else {
                DataOp::Maxnm
            },
            d: d_at(w, dp)?,
            n: n_at(w, dp)?,
            m: m_at(w, dp)?,
            double: dp,
        }),
        0b11 => match field(w, 19, 18) {
            // `VRINTA/N/P/M`, with `opc3 == 0b01`.
            0b10 if field(w, 7, 6) == 0b01 => Some(FpInsn::RintMode {
                mode: RoundMode::from_rm(field(w, 17, 16)),
                d: d_at(w, dp)?,
                m: m_at(w, dp)?,
                double: dp,
            }),
            // `VCVTA/N/P/M`, with bit 7 choosing signed or unsigned.
            0b11 if bit(w, 6) => Some(FpInsn::CvtMode {
                mode: RoundMode::from_rm(field(w, 17, 16)),
                d: rd(w),
                m: m_at(w, dp)?,
                signed: bit(w, 7),
                double: dp,
            }),
            _ => None,
        },
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Disassembly — the same description, printed
// ---------------------------------------------------------------------------

/// An `S` register, by number.
struct S(u8);

impl fmt::Display for S {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(S_NAMES[(self.0 & 31) as usize])
    }
}

/// A register at a precision: `sN`, or `dK` for the pair whose low single is
/// `S(2K)`.
struct R(u8, bool);

impl fmt::Display for R {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.1 {
            write!(f, "d{}", (self.0 & 31) / 2)
        } else {
            S(self.0).fmt(f)
        }
    }
}

/// The type suffix a data-processing mnemonic carries.
const fn ty(double: bool) -> &'static str {
    if double { "F64" } else { "F32" }
}

/// The name `VMRS`/`VMSR` prints for its `reg` field.
fn sysreg(reg: u8) -> &'static str {
    match reg {
        0 => "FPSID",
        1 => "FPSCR",
        5 => "MVFR2",
        6 => "MVFR1",
        7 => "MVFR0",
        8 => "FPEXC",
        _ => "<reserved>",
    }
}

impl fmt::Display for FpInsn {
    #[allow(clippy::too_many_lines)] // One arm per form; splitting hides the map.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            FpInsn::Data {
                op,
                d,
                n,
                m,
                double,
            } => write!(
                f,
                "{}.{} {}, {}, {}",
                op.mnemonic(),
                ty(double),
                R(d, double),
                R(n, double),
                R(m, double)
            ),
            FpInsn::Unary { op, d, m, double } => write!(
                f,
                "{}.{} {}, {}",
                op.mnemonic(),
                ty(double),
                R(d, double),
                R(m, double)
            ),
            FpInsn::MovImm {
                d,
                imm,
                double: false,
            } => write!(f, "VMOV.F32 {}, #0x{imm:08x}", S(d)),
            FpInsn::MovImm {
                d,
                imm,
                double: true,
            } => write!(f, "VMOV.F64 {}, #0x{imm:016x}", R(d, true)),
            FpInsn::Cmp {
                d,
                m,
                with_zero,
                signal_all,
                double,
            } => {
                let e = if signal_all { "E" } else { "" };
                let t = ty(double);
                if with_zero {
                    write!(f, "VCMP{e}.{t} {}, #0.0", R(d, double))
                } else {
                    write!(f, "VCMP{e}.{t} {}, {}", R(d, double), R(m, double))
                }
            }
            FpInsn::CvtInt {
                d,
                m,
                to_int,
                signed,
                round_zero,
                double,
            } => {
                let int = if signed { "S32" } else { "U32" };
                let t = ty(double);
                if to_int {
                    let r = if round_zero { "" } else { "R" };
                    write!(f, "VCVT{r}.{int}.{t} {}, {}", S(d), R(m, double))
                } else {
                    write!(f, "VCVT.{t}.{int} {}, {}", R(d, double), S(m))
                }
            }
            FpInsn::CvtMode {
                mode,
                d,
                m,
                signed,
                double,
            } => write!(
                f,
                "VCVT{}.{}.{} {}, {}",
                mode.suffix(),
                if signed { "S32" } else { "U32" },
                ty(double),
                S(d),
                R(m, double)
            ),
            FpInsn::RintMode { mode, d, m, double } => write!(
                f,
                "VRINT{}.{} {}, {}",
                mode.suffix(),
                ty(double),
                R(d, double),
                R(m, double)
            ),
            FpInsn::CvtFixed {
                d,
                to_fixed,
                unsigned,
                wide,
                frac,
                double,
            } => {
                let fx = match (unsigned, wide) {
                    (false, false) => "S16",
                    (false, true) => "S32",
                    (true, false) => "U16",
                    (true, true) => "U32",
                };
                let t = ty(double);
                let r = R(d, double);
                if to_fixed {
                    write!(f, "VCVT.{fx}.{t} {r}, {r}, #{frac}")
                } else {
                    write!(f, "VCVT.{t}.{fx} {r}, {r}, #{frac}")
                }
            }
            FpInsn::CvtHalf { d, m, to_half, top } => {
                let t = if top { "T" } else { "B" };
                if to_half {
                    write!(f, "VCVT{t}.F16.F32 {}, {}", S(d), S(m))
                } else {
                    write!(f, "VCVT{t}.F32.F16 {}, {}", S(d), S(m))
                }
            }
            FpInsn::CvtPrec { d, m, to_double } => {
                if to_double {
                    write!(f, "VCVT.F64.F32 {}, {}", R(d, true), S(m))
                } else {
                    write!(f, "VCVT.F32.F64 {}, {}", S(d), R(m, true))
                }
            }
            FpInsn::Sel {
                cond,
                d,
                n,
                m,
                double,
            } => write!(
                f,
                "VSEL{cond}.{} {}, {}, {}",
                ty(double),
                R(d, double),
                R(n, double),
                R(m, double)
            ),
            FpInsn::MovCore {
                to_fp,
                rt,
                n,
                scalar: true,
            } => {
                let scalar = alloc::format!("d{}[{}]", (n & 31) / 2, n & 1);
                if to_fp {
                    write!(f, "VMOV.32 {scalar}, {}", RegName(rt))
                } else {
                    write!(f, "VMOV.32 {}, {scalar}", RegName(rt))
                }
            }
            FpInsn::MovCore {
                to_fp,
                rt,
                n,
                scalar: false,
            } => {
                if to_fp {
                    write!(f, "VMOV {}, {}", S(n), RegName(rt))
                } else {
                    write!(f, "VMOV {}, {}", RegName(rt), S(n))
                }
            }
            FpInsn::MovCore2 {
                to_fp,
                rt,
                rt2,
                m,
                double: true,
            } => {
                if to_fp {
                    write!(f, "VMOV d{}, {}, {}", m / 2, RegName(rt), RegName(rt2))
                } else {
                    write!(f, "VMOV {}, {}, d{}", RegName(rt), RegName(rt2), m / 2)
                }
            }
            FpInsn::MovCore2 {
                to_fp,
                rt,
                rt2,
                m,
                double: false,
            } => {
                if to_fp {
                    write!(
                        f,
                        "VMOV {}, {}, {}, {}",
                        S(m),
                        S(m + 1),
                        RegName(rt),
                        RegName(rt2)
                    )
                } else {
                    write!(
                        f,
                        "VMOV {}, {}, {}, {}",
                        RegName(rt),
                        RegName(rt2),
                        S(m),
                        S(m + 1)
                    )
                }
            }
            FpInsn::Sys { to_core, rt, reg } => {
                if to_core {
                    let dest = if rt == 15 && reg == 1 {
                        "APSR_nzcv"
                    } else {
                        return write!(f, "VMRS {}, {}", RegName(rt), sysreg(reg));
                    };
                    write!(f, "VMRS {dest}, {}", sysreg(reg))
                } else {
                    write!(f, "VMSR {}, {}", sysreg(reg), RegName(rt))
                }
            }
            FpInsn::Mem {
                load,
                d,
                rn,
                imm,
                add,
                double,
            } => {
                let op = if load { "VLDR" } else { "VSTR" };
                let sign = if add { "" } else { "-" };
                let reg = if double {
                    alloc::format!("d{}", d / 2)
                } else {
                    alloc::format!("{}", S(d))
                };
                if imm == 0 && add {
                    write!(f, "{op} {reg}, [{}]", RegName(rn))
                } else {
                    write!(f, "{op} {reg}, [{}, #{sign}{imm}]", RegName(rn))
                }
            }
            FpInsn::Multi {
                load,
                d,
                rn,
                count,
                add,
                writeback,
                double,
            } => {
                let list = if double {
                    alloc::format!("d{}-d{}", d / 2, (d + count) / 2 - 1)
                } else {
                    alloc::format!("{}-{}", S(d), S(d + count - 1))
                };
                // `VPUSH`/`VPOP` is the `SP` spelling of the same encoding,
                // and is what a listing should say when it sees one.
                if rn == 13 && writeback {
                    if load && add {
                        return write!(f, "VPOP {{{list}}}");
                    }
                    if !load && !add {
                        return write!(f, "VPUSH {{{list}}}");
                    }
                }
                let op = if load { "VLDM" } else { "VSTM" };
                let mode = if add { "IA" } else { "DB" };
                let bang = if writeback { "!" } else { "" };
                write!(f, "{op}{mode} {}{bang}, {{{list}}}", RegName(rn))
            }
        }
    }
}
