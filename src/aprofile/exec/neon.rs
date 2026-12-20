//! Optional AArch32 integer Advanced SIMD subset. Arm DDI 0406C A7.4,
//! A7.7, A7.8, A8.8 and B1.11.1. A32 and T32 use different prefixes and
//! positions for U. They agree on the remaining 24 bits.
//!
//! A Q operand names an even/odd pair of VFP D registers. Operations
//! spanning halves read their inputs before writing either register.
//! The other operations act on each D independently.

use super::super::vfp::VfpRegs;
use super::{AccessKind, Ex, Exec, psr};
use crate::simd_int as lane;
use rsemu_core::value::{Endian, Width};

enum Operation {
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
        round: bool,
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

enum Immediate {
    Move,
    Or,
    Clear,
}

#[derive(Clone, Copy)]
enum Binary {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Bsl,
    Bit,
    Bif,
    Add,
    Sub,
    Mul,
    Mla,
    Mls,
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
    Pairwise(fn(u32, u64, u64) -> u64),
}

impl Binary {
    /// Table A7-9. Size selects the operation for the logical group.
    /// Only integer add/subtract accept 64-bit elements in this subset.
    fn decode(a: u32, b: bool, u: bool, size: u32) -> Option<Self> {
        use Binary::*;
        Some(match (a, b, u) {
            (1, true, false) => [And, Bic, Orr, Orn][size as usize],
            (1, true, true) => [Eor, Bsl, Bit, Bif][size as usize],
            (8, false, false) => Add,
            (8, false, true) => Sub,
            _ if size == 3 => return None,
            (3, false, false) => Sgt,
            (3, false, true) => Ugt,
            (3, true, false) => Sge,
            (3, true, true) => Uge,
            (6, false, false) => Smax,
            (6, false, true) => Umax,
            (6, true, false) => Smin,
            (6, true, true) => Umin,
            (8, true, false) => Test,
            (8, true, true) => Eq,
            (9, false, false) => Mla,
            (9, false, true) => Mls,
            (9, true, false) => Mul,
            (10, false, false) => Pairwise(lane::smax),
            (10, false, true) => Pairwise(lane::umax),
            (10, true, false) => Pairwise(lane::smin),
            (10, true, true) => Pairwise(lane::umin),
            (11, true, false) => Pairwise(lane::add),
            _ => return None,
        })
    }

    fn apply(&self, size: u32, d: u64, n: u64, m: u64) -> u64 {
        use Binary::*;
        let binary: fn(u32, u64, u64) -> u64 = match self {
            And => return n & m,
            Bic => return n & !m,
            Orr => return n | m,
            Orn => return n | !m,
            Eor => return n ^ m,
            Bsl => return (n & d) | (m & !d),
            Bit => return (n & m) | (d & !m),
            Bif => return (n & !m) | (d & m),
            Add => lane::add,
            Sub => lane::sub,
            Mul | Mla | Mls => lane::mul,
            Eq => lane::cmeq,
            Test => lane::cmtst,
            Sge => lane::cmge,
            Sgt => lane::cmgt,
            Uge => lane::cmhs,
            Ugt => lane::cmhi,
            Smax => lane::smax,
            Smin => lane::smin,
            Umax => lane::umax,
            Umin => lane::umin,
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
                return result as u64;
            }
        };
        let mut result = 0;
        for index in 0..(8 >> size) {
            let elem = |word| lane::elem(u128::from(word), size, index);
            let value = binary(size, elem(n), elem(m));
            let value = match self {
                Mla => lane::add(size, elem(d), value),
                Mls => lane::sub(size, elem(d), value),
                _ => value,
            };
            result = lane::set_elem(result, size, index, value);
        }
        result as u64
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
    Lane { index: u32, stride: u8 },
    All { stride: u8 },
}

fn memory(word: u32, d: u8) -> Option<Vector> {
    let rn = ((word >> 16) & 15) as u8;
    let load = word & (1 << 21) != 0;
    if rn == 15 {
        return None;
    }
    let (regs, size, alignment, transfer) = if word & (1 << 23) == 0 {
        // A8.8.320, .404 VLD1/VST1 multiple single elements.
        let align = (word >> 4) & 3;
        let regs = match (word >> 8) & 15 {
            7 if align <= 1 => 1,
            10 if align <= 2 => 2,
            6 if align <= 1 => 3,
            2 => 4,
            _ => return None,
        };
        (
            regs,
            (word >> 6) & 3,
            if align == 0 { 1 } else { 4 << align },
            Transfer::Multiple,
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

/// DDI 0406C A7-12 and A7-13. VMOVL is VSHLL with a zero shift.
/// The maximum shift and VMOVN have separate encodings. A narrowing
/// shift uses bit 6 for rounding and can target an odd D register.
fn resize(word: u32, d: u8, m: u8, u: bool, special: bool) -> Option<Vector> {
    let op = (word >> 8) & 15;
    let (size, shift) = if special {
        let size = (word >> 18) & 3;
        if size == 3 {
            return None;
        }
        (size, if op == 3 { 8 << size } else { 0 })
    } else {
        let imm = (word >> 16) & 63;
        let size = imm.ilog2() - 3;
        (
            size,
            if op == 10 {
                imm - (8 << size)
            } else {
                (16 << size) - imm
            },
        )
    };
    let (regs, operation) = match op {
        3 | 10 if d & 1 == 0 && word & 64 == 0 => (
            2,
            Operation::Widen {
                m,
                size,
                shift,
                signed: !u,
            },
        ),
        2 | 8 if m & 1 == 0 && (special || !u) => (
            1,
            Operation::Narrow {
                m,
                size,
                shift,
                round: word & 64 != 0,
            },
        ),
        _ => return None,
    };
    Some(Vector { d, regs, operation })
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
    let special = word & 0x00b0_0010 == 0x00b0_0000;
    // A8.8.419 VTBL/VTBX always operate on a single D. Bit 6 selects
    // whether out-of-range indices preserve the destination byte.
    if special && u && word & 0xc00 == 0x800 {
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
    let shift = word & 0x0080_0090 == 0x0080_0010 && word & 0x0038_0000 != 0;
    if (special && u && word & 0x0003_0ec0 == 0x0002_0200) || (shift && word & 0x0d00 == 0x0800) {
        return resize(word, d, m, u, special);
    }
    if q && d & 1 != 0 {
        return None;
    }
    let operation = if special && !u {
        // A8.8.316 VEXT selects a byte offset in the concatenation m:n.
        let offset = (word >> 8) & 15;
        if (q && (n | m) & 1 != 0) || (!q && offset >= 8) {
            return None;
        }
        Operation::Extract { n, m, offset }
    } else if special && word & 0x30e00 == 0 {
        // DDI 0406C table A7-13, VREV16, VREV32 and VREV64. The
        // element must be smaller than its containing group.
        let size = (word >> 18) & 3;
        let group = 3 - ((word >> 7) & 3);
        if size >= group || (q && m & 1 != 0) {
            return None;
        }
        Operation::Reverse { m, size, group }
    } else if special && word & 0x0003_0e00 == 0x0002_0000 {
        let size = (word >> 18) & 3;
        if size == 3 || (q && m & 1 != 0) {
            return None;
        }
        let op = match (word >> 7) & 3 {
            0 if size == 0 => Permutation::Swap,
            1 => Permutation::Transpose,
            2 if q || size != 2 => Permutation::Unzip,
            3 if q || size != 2 => Permutation::Zip,
            _ => return None,
        };
        Operation::Permute { op, m, size }
    } else if special && word & 0xf80 == 0xc00 {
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
    } else if word & (1 << 23) == 0 {
        if q && (n | m) & 1 != 0 {
            return None;
        }
        let size = (word >> 20) & 3;
        let op = Binary::decode((word >> 8) & 15, word & 16 != 0, u, size)?;
        if q && matches!(op, Binary::Pairwise(_)) {
            return None;
        }
        Operation::Register { op, n, m, size }
    } else if word & 0x0038_0090 == 0x10 {
        immediate(word, u)?
    } else {
        return None;
    };
    Some(Vector {
        d,
        regs: if q { 2 } else { 1 },
        operation,
    })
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

impl Exec<'_> {
    pub(super) fn execute_neon(&mut self, word: u32) -> Ex {
        let Some(Vector { d, regs, operation }) = decode(word, self.flag(psr::T)) else {
            self.undefined_instruction();
            return Ok(());
        };
        // B1.11.1 CheckAdvSIMDEnabled. CP10 and CP11 must agree.
        // Treat D32DIS without ASEDIS (UNPREDICTABLE) as disabled.
        let cpacr = self.regime.cp_access;
        let access = (cpacr >> 20) & 15;
        if !(access == 15 || (access == 5 && self.privileged()))
            || cpacr >> 30 != 0
            || !self.state.vfp.enabled()
        {
            self.fp_access_denied();
            return Ok(());
        }
        match operation {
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
                round,
            } => {
                let v = &mut self.state.vfp;
                let src = read_vector(v, m, 2);
                let mut result = 0;
                let bias = if round { 1 << (shift - 1) } else { 0 };
                for i in 0..(8 >> size) {
                    let x = lane::elem(src, size + 1, i);
                    result = lane::set_elem(result, size, i, x.wrapping_add(bias) >> shift);
                }
                v.set_d(d, result as u64);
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
            Operation::Register { op, n, m, size } => {
                let v = &mut self.state.vfp;
                for i in 0..regs {
                    v.set_d(d + i, op.apply(size, v.d(d + i), v.d(n + i), v.d(m + i)));
                }
            }
            Operation::Memory(memory) => return self.neon_memory(memory, d, regs),
        }
        Ok(())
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
        for i in 0..regs {
            let address = base.wrapping_add(u32::from(i) << size);
            match transfer {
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
