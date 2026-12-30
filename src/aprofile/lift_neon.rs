//! Advanced SIMD in A32 and Thumb-2 blocks. The interpreter decoder
//! selects these forms and checks all register limits. The block uses
//! VFP's D slots and shares its entry checks and predication.
use super::{Lifter, Opcode, Temp, Type};
use crate::aprofile::exec::neon::{Immediate, InBlock, Lifted, Logic};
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
