//! Integer IR operations common to the A-profile and M-profile frontends.
//! Each frontend owns its instruction decoder, register slots, PC convention,
//! control flow and ticks. Register shifts, NZCV arithmetic and tests on
//! condition fields have the same meaning in both profiles.

use rsemu_ir::{BlockBuilder, Cond as IrCond, Const, Opcode, Temp, Type};

pub(crate) enum RegShift {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

pub(crate) trait IntegerIr {
    fn ir(&mut self) -> &mut BlockBuilder;
    fn flag(&mut self, i: usize) -> Temp;

    fn k32(&mut self, value: u32) -> Temp {
        self.ir().imm(Type::I32, Const::Int(u128::from(value)))
    }

    fn bit(&mut self, value: bool) -> Temp {
        self.ir().imm(Type::I1, Const::Int(u128::from(value)))
    }

    fn bin(&mut self, op: Opcode, a: Temp, b: Temp) -> Temp {
        self.ir().binary(op, Type::I32, a, b)
    }

    fn not(&mut self, a: Temp) -> Temp {
        self.ir().unary(Opcode::NOT, Type::I32, a)
    }

    fn shl_k(&mut self, a: Temp, by: u32) -> Temp {
        if by == 0 {
            return a;
        }
        let k = self.k32(by);
        self.bin(Opcode::SHL, a, k)
    }

    fn shr_k(&mut self, a: Temp, by: u32) -> Temp {
        if by == 0 {
            return a;
        }
        let k = self.k32(by);
        self.bin(Opcode::SHR, a, k)
    }

    fn sar_k(&mut self, a: Temp, by: u32) -> Temp {
        if by == 0 {
            return a;
        }
        let k = self.k32(by);
        self.bin(Opcode::SAR, a, k)
    }

    fn and_k(&mut self, a: Temp, mask: u32) -> Temp {
        let k = self.k32(mask);
        self.bin(Opcode::AND, a, k)
    }

    /// Bit `k` of `v`, as one bit.
    fn bit_of(&mut self, v: Temp, k: u32) -> Temp {
        let m = self.and_k(v, 1 << (k & 31));
        let zero = self.k32(0);
        self.ir().setcond(IrCond::Ne, Type::I32, m, zero)
    }

    /// Bit `k` of `v` for a `k` held in a temporary below thirty-two.
    fn bit_at(&mut self, v: Temp, k: Temp) -> Temp {
        let shifted = self.bin(Opcode::SHR, v, k);
        let m = self.and_k(shifted, 1);
        let zero = self.k32(0);
        self.ir().setcond(IrCond::Ne, Type::I32, m, zero)
    }

    fn select(&mut self, ty: Type, cond: Temp, then: Temp, other: Temp) -> Temp {
        self.ir().emit(Opcode::MOVCOND, ty, &[cond, then, other])
    }

    /// `Shift_C` by a register's bottom byte, as `exec::shift_reg`.
    ///
    /// Every out-of-range case is selected rather than left to the shift op:
    /// the IR leaves a shift by the width or more undefined, and the
    /// architecture defines all of them.
    fn shift_reg(&mut self, ty: RegShift, v: Temp, amount: Temp) -> (Temp, Temp) {
        let cin = self.flag(2);
        let zero = self.k32(0);
        let k32 = self.k32(32);
        let low = self.and_k(amount, 31);
        let is_zero = self.ir().setcond(IrCond::Eq, Type::I32, amount, zero);
        let (result, c) = match ty {
            RegShift::Lsl => {
                let shifted = self.bin(Opcode::SHL, v, low);
                let big = self.ir().setcond(IrCond::GeU, Type::I32, amount, k32);
                let result = self.select(Type::I32, big, zero, shifted);
                // Bit 32 - amount, for an amount of one to thirty-two.
                let at = self.bin(Opcode::SUB, k32, amount);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                let past = self.ir().setcond(IrCond::GtU, Type::I32, amount, k32);
                let no = self.bit(false);
                let c = self.select(Type::I1, past, no, c);
                (result, c)
            }
            RegShift::Lsr => {
                let shifted = self.bin(Opcode::SHR, v, low);
                let big = self.ir().setcond(IrCond::GeU, Type::I32, amount, k32);
                let result = self.select(Type::I32, big, zero, shifted);
                let one = self.k32(1);
                let at = self.bin(Opcode::SUB, amount, one);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                let past = self.ir().setcond(IrCond::GtU, Type::I32, amount, k32);
                let no = self.bit(false);
                let c = self.select(Type::I1, past, no, c);
                (result, c)
            }
            RegShift::Asr => {
                let big = self.ir().setcond(IrCond::GeU, Type::I32, amount, k32);
                let k31 = self.k32(31);
                let by = self.select(Type::I32, big, k31, amount);
                let result = self.bin(Opcode::SAR, v, by);
                // Bit amount - 1, which is bit 31 once the amount is past it.
                let one = self.k32(1);
                let at = self.select(Type::I32, big, k32, amount);
                let at = self.bin(Opcode::SUB, at, one);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                (result, c)
            }
            // `RRX` has no register form; `DecodeRegShift` never makes one.
            RegShift::Ror => {
                let result = self.bin(Opcode::ROTR, v, low);
                // Bit (amount - 1) mod 32: bit 31 for a multiple of 32.
                let one = self.k32(1);
                let at = self.bin(Opcode::SUB, low, one);
                let at = self.and_k(at, 31);
                let c = self.bit_at(v, at);
                (result, c)
            }
        };
        let result = self.select(Type::I32, is_zero, v, result);
        let c = self.select(Type::I1, is_zero, cin, c);
        (result, c)
    }

    /// `AddWithCarry(a, b, carry)` with its carry and overflow, as
    /// `exec::alu`'s `add` — the carry from unsigned comparisons rather than
    /// [`Opcode::ADDC`], which `jit::x86` refuses (`cpu::arm::a64::lift` has
    /// the argument).
    fn add_with_carry(&mut self, a: Temp, b: Temp, carry: Option<Temp>) -> (Temp, Temp, Temp) {
        let t = self.bin(Opcode::ADD, a, b);
        let (sum, c) = match carry {
            None => {
                let c = self.ir().setcond(IrCond::LtU, Type::I32, t, a);
                (t, c)
            }
            Some(cin) => {
                let c1 = self.ir().setcond(IrCond::LtU, Type::I32, t, a);
                let wide = self.ir().unary(Opcode::EXT_Z, Type::I32, cin);
                let s = self.bin(Opcode::ADD, t, wide);
                let c2 = self.ir().setcond(IrCond::LtU, Type::I32, s, t);
                let c = self.ir().binary(Opcode::OR, Type::I1, c1, c2);
                (s, c)
            }
        };
        // `(a ^ sum) & (b ^ sum)` at the sign bit: both operands differ in
        // sign from the result.
        let x = self.bin(Opcode::XOR, a, sum);
        let y = self.bin(Opcode::XOR, b, sum);
        let both = self.bin(Opcode::AND, x, y);
        let zero = self.k32(0);
        let v = self.ir().setcond(IrCond::LtS, Type::I32, both, zero);
        (sum, c, v)
    }

    /// `AddWithCarry(a, NOT(b), 1)`: the carry is "no borrow", `a >=u b`.
    fn sub(&mut self, a: Temp, b: Temp) -> (Temp, Temp, Temp) {
        let r = self.bin(Opcode::SUB, a, b);
        let c = self.ir().setcond(IrCond::GeU, Type::I32, a, b);
        let x = self.bin(Opcode::XOR, a, b);
        let y = self.bin(Opcode::XOR, a, r);
        let both = self.bin(Opcode::AND, x, y);
        let zero = self.k32(0);
        let v = self.ir().setcond(IrCond::LtS, Type::I32, both, zero);
        (r, c, v)
    }

    /// Whether an ARM condition holds, as one bit; `None` for *always*.
    fn cond_holds(&mut self, cond: u8) -> Option<Temp> {
        let invert = cond & 1 == 1 && cond != 0b1111;
        let base = match (cond >> 1) & 7 {
            0 => self.flag(1),
            1 => self.flag(2),
            2 => self.flag(0),
            3 => self.flag(3),
            4 => {
                let c = self.flag(2);
                let z = self.flag(1);
                self.ir().emit(Opcode::ANDC, Type::I1, &[c, z])
            }
            5 => {
                let n = self.flag(0);
                let v = self.flag(3);
                let differ = self.ir().binary(Opcode::XOR, Type::I1, n, v);
                self.ir().unary(Opcode::NOT, Type::I1, differ)
            }
            6 => {
                let n = self.flag(0);
                let v = self.flag(3);
                let z = self.flag(1);
                let differ = self.ir().binary(Opcode::XOR, Type::I1, n, v);
                let same = self.ir().unary(Opcode::NOT, Type::I1, differ);
                self.ir().emit(Opcode::ANDC, Type::I1, &[same, z])
            }
            _ => return None,
        };
        Some(if invert {
            self.ir().unary(Opcode::NOT, Type::I1, base)
        } else {
            base
        })
    }

    /// `RBIT`, as halves, bytes, nibbles, pairs and bits swapped in turn.
    fn rbit(&mut self, v: Temp) -> Temp {
        let mut x = v;
        for (shift, mask) in [
            (1, 0x5555_5555u32),
            (2, 0x3333_3333),
            (4, 0x0f0f_0f0f),
            (8, 0x00ff_00ff),
        ] {
            let lo = self.and_k(x, mask);
            let lo = self.shl_k(lo, shift);
            let hi = self.shr_k(x, shift);
            let hi = self.and_k(hi, mask);
            x = self.bin(Opcode::OR, lo, hi);
        }
        let k = self.k32(16);
        self.bin(Opcode::ROTR, x, k)
    }

    /// `REV`: the four bytes reversed.
    fn rev(&mut self, v: Temp) -> Temp {
        let swapped = self.rev16(v);
        let k = self.k32(16);
        self.bin(Opcode::ROTR, swapped, k)
    }

    /// `REV16`: the bytes of each halfword swapped.
    fn rev16(&mut self, v: Temp) -> Temp {
        let lo = self.shr_k(v, 8);
        let lo = self.and_k(lo, 0x00ff_00ff);
        let hi = self.shl_k(v, 8);
        let hi = self.and_k(hi, 0xff00_ff00);
        self.bin(Opcode::OR, lo, hi)
    }
}
