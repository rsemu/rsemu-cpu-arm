//! Advanced SIMD in A32 and Thumb-2 blocks. The interpreter decoder
//! selects these forms and checks all register limits. The block uses
//! VFP's D slots and shares its entry checks and predication.
use super::{Lifter, Opcode, Temp, Type};
use crate::aprofile::exec::neon::{Immediate, InBlock, Lifted, Logic, Packed, PackedShift};
use crate::lift32::IntegerIr;

impl Lifter {
    /// The Advanced SIMD operations that use the D slots directly. Q
    /// registers are even/odd pairs, so a logical operation on one half
    /// never overwrites an input of the other half, even with aliases.
    pub(in crate::aprofile::lift) fn vector(&mut self, insn: Lifted, visible: u32) {
        let Lifted { d, regs, op } = insn;
        match op {
            // A8.8.320 and the matching store. In little-endian plain
            // memory a D register holds two consecutive words whatever
            // the element size. The normal word access path refuses
            // devices, watches, non-resident translations and unaligned
            // addresses.
            InBlock::Whole {
                rn,
                rm,
                load,
                alignment,
                size,
            } => {
                let base = self.reg(rn, visible);
                let address = if alignment > 4 {
                    // Fold a stricter :64/:128/:256 requirement into the word
                    // alignment guard. Bit zero forces a miss in generated code
                    // and refusal in lifted_address *before* translation. The
                    // interpreter sees the original Rn and faults on that address.
                    let low = self.and_k(base, alignment - 1);
                    let zero = self.k32(0);
                    let ok = self.b.setcond(rsemu_ir::Cond::Eq, Type::I32, low, zero);
                    let one = self.k32(1);
                    let refused = self.bin(Opcode::OR, base, one);
                    self.select(Type::I32, ok, base, refused)
                } else {
                    base
                };
                self.transfer(load, true, d, regs, address);
                // transfer already charged two words per register plus one
                // for a load. Charge the remaining element accesses, matching
                // Exec::neon_transfer_d (a 64-bit lane is two word accesses).
                let per = 8u64 >> size.min(2);
                if per > 2 {
                    self.charge(u64::from(regs) * (per - 2));
                }
                if rm != 15 {
                    let delta = if rm == 13 {
                        self.k32(u32::from(regs) * 8)
                    } else {
                        self.reg(rm, visible)
                    };
                    self.r[rn as usize] = Some(self.bin(Opcode::ADD, base, delta));
                }
            }
            InBlock::Duplicate { rt, size } => {
                let value = self.reg(rt, visible);
                self.duplicate(d, regs, size, value);
            }
            InBlock::Broadcast { m, size, index } => {
                // Read once before writing either half of a Q register.
                let value = self.lane(m, size, index);
                self.duplicate(d, regs, size, value);
            }
            InBlock::Lane {
                rt,
                size,
                index,
                to_core,
                unsigned,
            } => {
                let bits = 8 << size;
                if to_core {
                    let value = self.lane(d, size, index);
                    self.r[rt as usize] = Some(if unsigned {
                        value
                    } else {
                        self.sign_extend(value, bits)
                    });
                } else {
                    let at = bits * index;
                    let old = self.double(d);
                    let mask = ((1u64 << bits) - 1) << at;
                    let value = self.reg(rt, visible);
                    let value = self.b.unary(Opcode::EXT_Z, Type::I64, value);
                    let by = self.k64(u64::from(at));
                    let value = self.b.binary(Opcode::SHL, Type::I64, value, by);
                    let mask = self.k64(mask);
                    let value = self.merge_bits(mask, value, old);
                    self.set_fp(true, d, value);
                }
            }
            InBlock::Immediate { op, value } => {
                let k = self.k64(value);
                for i in d..d + regs {
                    let value = match op {
                        Immediate::Move => k,
                        Immediate::Or | Immediate::Clear => {
                            let old = self.double(i);
                            let ir = if matches!(op, Immediate::Or) {
                                Opcode::OR
                            } else {
                                Opcode::ANDC
                            };
                            self.b.binary(ir, Type::I64, old, k)
                        }
                    };
                    self.set_fp(true, i, value);
                }
            }
            InBlock::Integer { op, n, m, size } => {
                for i in 0..regs {
                    let a = self.double(n + i);
                    let b = self.double(m + i);
                    let result = self.integer_lanes(op, 8 << size, a, b);
                    self.set_fp(true, d + i, result);
                }
            }
            InBlock::Extract { n, m, offset } => {
                // VEXT can read both source halves for either output.
                // Capture both results before writing an overlapping Qd.
                let word = |i| if i < regs { n + i } else { m + (i - regs) };
                let mut read = |i| {
                    let at = (offset / 8) as u8 + i;
                    let lo = self.double(word(at));
                    let shift = (offset % 8) * 8;
                    if shift == 0 {
                        return lo;
                    }
                    let hi = self.double(word(at + 1));
                    let right = self.k64(u64::from(shift));
                    let left = self.k64(u64::from(64 - shift));
                    let lo = self.b.binary(Opcode::SHR, Type::I64, lo, right);
                    let hi = self.b.binary(Opcode::SHL, Type::I64, hi, left);
                    self.b.binary(Opcode::OR, Type::I64, lo, hi)
                };
                let low = read(0);
                let high = (regs == 2).then(|| read(1));
                self.set_fp(true, d, low);
                if let Some(high) = high {
                    self.set_fp(true, d + 1, high);
                }
            }
            InBlock::Shift {
                op,
                m,
                size,
                amount,
            } => {
                for i in 0..regs {
                    let src = self.double(m + i);
                    let value = self.shift_lanes(op, 8 << size, amount, d + i, src);
                    self.set_fp(true, d + i, value);
                }
            }
            InBlock::Logical { op, n, m } => {
                for i in 0..regs {
                    let a = self.double(n + i);
                    let b = self.double(m + i);
                    let value = match op {
                        Logic::And => self.b.binary(Opcode::AND, Type::I64, a, b),
                        Logic::Bic => self.b.binary(Opcode::ANDC, Type::I64, a, b),
                        Logic::Orr if n == m => a, // VMOV
                        Logic::Orr => self.b.binary(Opcode::OR, Type::I64, a, b),
                        Logic::Orn => {
                            let inv = self.b.unary(Opcode::NOT, Type::I64, b);
                            self.b.binary(Opcode::OR, Type::I64, a, inv)
                        }
                        Logic::Eor => self.b.binary(Opcode::XOR, Type::I64, a, b),
                        Logic::Bsl | Logic::Bit | Logic::Bif => {
                            let old = self.double(d + i);
                            match op {
                                Logic::Bsl => self.merge_bits(old, a, b),
                                Logic::Bit => self.merge_bits(b, a, old),
                                _ => self.merge_bits(b, old, a),
                            }
                        }
                    };
                    self.set_fp(true, d + i, value);
                }
            }
        }
    }

    /// Keep packed integers in one I64 slot, even on hosts without SIMD.
    fn integer_lanes(&mut self, op: Packed, bits: u32, a: Temp, b: Temp) -> Temp {
        use Packed::*;
        if bits == 64 {
            let ir = match op {
                Add => Opcode::ADD,
                Sub => Opcode::SUB,
                _ => unreachable!("only VADD and VSUB admit 64-bit integer lanes"),
            };
            return self.b.binary(ir, Type::I64, a, b);
        }
        let lane = u64::MAX >> (64 - bits);
        let top = self.k64((u64::MAX / lane) << (bits - 1));
        match op {
            Add | Sub => {
                // Reserve the top bit for carry (or set it for borrow).
                // Restore the two inputs' top-bit contribution with XOR.
                let sub = matches!(op, Sub);
                let low_a = self.b.binary(
                    if sub { Opcode::OR } else { Opcode::ANDC },
                    Type::I64,
                    a,
                    top,
                );
                let low_b = self.b.binary(Opcode::ANDC, Type::I64, b, top);
                let ir = if sub { Opcode::SUB } else { Opcode::ADD };
                let result = self.b.binary(ir, Type::I64, low_a, low_b);
                let high = self.b.binary(Opcode::XOR, Type::I64, a, b);
                let high = if sub {
                    self.b.binary(Opcode::ANDC, Type::I64, top, high)
                } else {
                    self.b.binary(Opcode::AND, Type::I64, top, high)
                };
                self.b.binary(Opcode::XOR, Type::I64, result, high)
            }
            Eq | Test => {
                // Any nonzero low bits carry into the top bit on adding
                // 0x7f (or 0x7fff, ...). Include the original top bit,
                // then expand one bit per lane into an all-ones mask.
                let eq = matches!(op, Eq);
                let ir = if eq { Opcode::XOR } else { Opcode::AND };
                let x = self.b.binary(ir, Type::I64, a, b);
                let low = self.b.binary(Opcode::ANDC, Type::I64, x, top);
                let bias = self.b.unary(Opcode::NOT, Type::I64, top);
                let sum = self.b.binary(Opcode::ADD, Type::I64, low, bias);
                let any = self.b.binary(Opcode::OR, Type::I64, sum, x);
                let ir = if eq { Opcode::ANDC } else { Opcode::AND };
                let high = self.b.binary(ir, Type::I64, top, any);
                self.expand_lane_bits(high, bits)
            }
            Sge | Uge | Sgt | Ugt | Smax | Umax | Smin | Umin => {
                // (a | top) - (b & !top) never borrows across lanes.
                // Its top bits compare the low bits in each lane. If the
                // high bits differ, the larger operand has its high bit
                // set for unsigned lanes and clear for signed lanes.
                // a > b is !(b >= a), including when a == b.
                let strict = matches!(op, Sgt | Ugt);
                let (lhs, rhs) = if strict { (b, a) } else { (a, b) };
                let lhs_low = self.b.binary(Opcode::OR, Type::I64, lhs, top);
                let rhs_low = self.b.binary(Opcode::ANDC, Type::I64, rhs, top);
                let diff = self.b.binary(Opcode::SUB, Type::I64, lhs_low, rhs_low);
                let different = self.b.binary(Opcode::XOR, Type::I64, lhs, rhs);
                let unsigned = matches!(op, Uge | Ugt | Umax | Umin);
                let ge = self.merge_bits(different, if unsigned { lhs } else { rhs }, diff);
                let ir = if strict { Opcode::ANDC } else { Opcode::AND };
                let high = self.b.binary(ir, Type::I64, top, ge);
                let mask = self.expand_lane_bits(high, bits);
                match op {
                    Smax | Umax => self.merge_bits(mask, a, b),
                    Smin | Umin => self.merge_bits(mask, b, a),
                    _ => mask,
                }
            }
        }
    }

    /// Each input lane is zero or its top bit. Map the latter to all
    /// ones without carrying into the next lane.
    fn expand_lane_bits(&mut self, high: Temp, bits: u32) -> Temp {
        let count = self.k64(u64::from(bits - 1));
        let ones = self.b.binary(Opcode::SHR, Type::I64, high, count);
        let mask = self.k64(u64::MAX >> (64 - bits));
        self.b.binary(Opcode::MUL, Type::I64, ones, mask)
    }

    fn shift_lanes(&mut self, op: PackedShift, bits: u32, amount: u32, d: u8, src: Temp) -> Temp {
        use PackedShift::*;
        // The decoder gives left counts in 0..bits and right counts in
        // 1..=bits. A full-width right shift must not wrap back to zero.
        let left = matches!(op, Left | InsertLeft);
        let lane = u64::MAX >> (64 - bits);
        let ones = u64::MAX / lane;
        let keep = if left {
            (lane << amount) & lane
        } else {
            lane.checked_shr(amount).unwrap_or(0)
        };
        let mask = self.k64(keep * ones);
        let moved = if keep == 0 {
            self.k64(0)
        } else {
            let by = self.k64(u64::from(amount));
            let ir = if left { Opcode::SHL } else { Opcode::SHR };
            self.b.binary(ir, Type::I64, src, by)
        };
        if matches!(op, InsertLeft | InsertRight) {
            let old = self.double(d);
            return self.merge_bits(mask, moved, old);
        }
        let mut result = self.b.binary(Opcode::AND, Type::I64, moved, mask);
        if let Right {
            unsigned,
            accumulate,
        } = op
        {
            if !unsigned {
                // Replicate the original sign bit into the vacated positions.
                let by = self.k64(u64::from(bits - 1));
                let signs = self.b.binary(Opcode::SHR, Type::I64, src, by);
                let lsb = self.k64(ones);
                let signs = self.b.binary(Opcode::AND, Type::I64, signs, lsb);
                let fill = self.k64(lane ^ keep);
                let signs = self.b.binary(Opcode::MUL, Type::I64, signs, fill);
                result = self.b.binary(Opcode::OR, Type::I64, result, signs);
            }
            if accumulate {
                let old = self.double(d);
                result = self.integer_lanes(Packed::Add, bits, old, result);
            }
        }
        result
    }

    fn merge_bits(&mut self, mask: Temp, yes: Temp, no: Temp) -> Temp {
        let yes = self.b.binary(Opcode::AND, Type::I64, yes, mask);
        let no = self.b.binary(Opcode::ANDC, Type::I64, no, mask);
        self.b.binary(Opcode::OR, Type::I64, yes, no)
    }

    fn lane(&mut self, d: u8, size: u32, index: u32) -> Temp {
        let bits = 8 << size;
        let value = self.double(d);
        let by = self.k64(u64::from(bits * index));
        let shifted = self.b.binary(Opcode::SHR, Type::I64, value, by);
        let word = self.b.unary(Opcode::TRUNC, Type::I32, shifted);
        self.and_k(word, u32::MAX >> (32 - bits))
    }

    fn duplicate(&mut self, d: u8, regs: u8, size: u32, value: Temp) {
        // Multiplication by 0x0101..., 0x00010001... or 0x0000000100000001
        // replicates a masked lane without carry into the adjacent lane.
        let mask = u32::MAX >> (32 - (8 << size));
        let lane = self.and_k(value, mask);
        let wide = self.b.unary(Opcode::EXT_Z, Type::I64, lane);
        let ones = self.k64(u64::MAX / u64::from(mask));
        let result = self.b.binary(Opcode::MUL, Type::I64, wide, ones);
        for i in d..d + regs {
            self.set_fp(true, i, result);
        }
    }
}
