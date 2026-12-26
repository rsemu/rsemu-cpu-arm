//! Packed arithmetic through pure IR helpers. Only scalar operands cross
//! this boundary. The instruction's predicate, destination registers, GE,
//! sticky Q and extra cycles stay in the block. See ARM DDI 0100I A4.

use super::{ExtendSize, GE, Insn, Lifter, Opcode, Q, Temp, Type};
use crate::aprofile::media::{self, ParKind, ParOp, ParShape};
use crate::lift32::IntegerIr;

// The high byte names the operation, the low byte holds its static arguments.
const PAR: u32 = 0x100;
const SEL: u32 = 0x200;
const EXT: u32 = 0x300;
const SAT: u32 = 0x400;
const USAD: u32 = 0x500;
const DUAL: u32 = 0x600;
const LONG: u32 = 0x700;
const HIGH: u32 = 0x800;
const UMAAL: u32 = 0x900;

const KINDS: [ParKind; 6] = [
    ParKind::S,
    ParKind::Q,
    ParKind::Sh,
    ParKind::U,
    ParKind::Uq,
    ParKind::Uh,
];
const SHAPES: [ParShape; 6] = [
    ParShape::Add16,
    ParShape::Asx,
    ParShape::Sax,
    ParShape::Sub16,
    ParShape::Add8,
    ParShape::Sub8,
];

fn par_id(op: ParOp) -> u32 {
    let kind = KINDS
        .iter()
        .position(|k| *k == op.kind)
        .expect("known kind");
    let shape = SHAPES
        .iter()
        .position(|s| *s == op.shape)
        .expect("known shape");
    PAR | ((kind as u32) << 3) | shape as u32
}

impl Lifter {
    fn with_q(&mut self, id: u32, args: &[Temp]) -> Temp {
        let (v, sat) = self.b.call_pure(Type::I32, Some(Type::I1), id, args);
        let q = self.flag(Q);
        self.flags[Q] = Some(
            self.b
                .binary(Opcode::OR, Type::I1, q, sat.expect("saturation flag")),
        );
        v
    }

    pub(super) fn packed(&mut self, op: Insn, pc: u32) {
        let (rd, v) = match op {
            Insn::Parallel { op, rd, rn, rm } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let (v, ge) = self
                    .b
                    .call_pure(Type::I32, Some(Type::I32), par_id(op), &[a, b]);
                if op.kind.sets_ge() {
                    self.flags[GE] = ge;
                }
                (rd, v)
            }
            Insn::Sel { rd, rn, rm } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let ge = self.flag(GE);
                (rd, self.b.call_pure(Type::I32, None, SEL, &[a, b, ge]).0)
            }
            Insn::Extend {
                rd,
                rn,
                rm,
                signed,
                rotate,
                ..
            } => {
                let add = self.optional(rn, pc);
                let b = self.reg(rm, pc);
                let id = EXT | (u32::from(rotate) << 1) | u32::from(signed);
                (rd, self.b.call_pure(Type::I32, None, id, &[add, b]).0)
            }
            Insn::Saturate {
                rd,
                rn,
                unsigned,
                bits,
                asr,
                amount,
            } => {
                let a = self.reg(rn, pc);
                let n = u32::from(amount);
                let a = if asr {
                    self.sar_k(a, if n == 0 { 31 } else { n })
                } else {
                    self.shl_k(a, n)
                };
                let id = SAT | (u32::from(unsigned) << 6) | u32::from(bits);
                (rd, self.with_q(id, &[a]))
            }
            Insn::Saturate16 {
                rd,
                rn,
                unsigned,
                bits,
            } => {
                let a = self.reg(rn, pc);
                let id = SAT | 0x80 | (u32::from(unsigned) << 6) | u32::from(bits);
                (rd, self.with_q(id, &[a]))
            }
            Insn::DualMul { rd, rn, rm, ra, .. }
            | Insn::MulHigh { rd, rn, rm, ra, .. }
            | Insn::Usad8 { rd, rn, rm, ra } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let acc = self.optional(ra, pc);
                let args = &[a, b, acc];
                let result = match op {
                    Insn::DualMul { sub, exchange, .. } => {
                        self.charge(1);
                        let id = DUAL | u32::from(sub) | (u32::from(exchange) << 1);
                        self.with_q(id, args)
                    }
                    Insn::MulHigh { sub, round, .. } => {
                        self.charge(if ra.is_some() { 2 } else { 1 });
                        let id = HIGH | u32::from(sub) | (u32::from(round) << 1);
                        self.b.call_pure(Type::I32, None, id, args).0
                    }
                    _ => self.b.call_pure(Type::I32, None, USAD, args).0,
                };
                (rd, result)
            }
            Insn::DualMulLong {
                rdhi, rdlo, rn, rm, ..
            }
            | Insn::Umaal { rdhi, rdlo, rn, rm } => {
                let a = self.reg(rn, pc);
                let b = self.reg(rm, pc);
                let lo = self.reg(rdlo, pc);
                let hi = self.reg(rdhi, pc);
                let id = match op {
                    Insn::DualMulLong { sub, exchange, .. } => {
                        LONG | u32::from(sub) | (u32::from(exchange) << 1)
                    }
                    _ => UMAAL,
                };
                self.charge(2);
                let (lo, hi) = self
                    .b
                    .call_pure(Type::I32, Some(Type::I32), id, &[a, b, lo, hi]);
                self.r[rdlo as usize] = Some(lo);
                self.r[rdhi as usize] = hi;
                return;
            }
            _ => unreachable!("checked during block selection"),
        };
        self.r[rd as usize] = Some(v);
    }

    fn optional(&mut self, reg: Option<u8>, pc: u32) -> Temp {
        match reg {
            Some(r) => self.reg(r, pc),
            None => self.k32(0),
        }
    }
}

pub(in crate::aprofile) fn helper(id: u32, args: &[u128]) -> Option<(u128, u128)> {
    let a = *args.first()? as u32;
    let b = args.get(1).copied().unwrap_or(0) as u32;
    let c = args.get(2).copied().unwrap_or(0) as u32;
    let d = args.get(3).copied().unwrap_or(0) as u32;
    let (lo, hi) = match id & !0xff {
        PAR => {
            let op = ParOp {
                kind: *KINDS.get(((id >> 3) & 7) as usize)?,
                shape: *SHAPES.get((id & 7) as usize)?,
            };
            let (v, ge) = media::parallel(op, a, b);
            (v, u32::from(ge.unwrap_or(0)))
        }
        SEL => (media::select(c as u8, a, b), 0),
        EXT => (
            media::extend(ExtendSize::Byte16, id & 1 != 0, a, b, 8 * ((id >> 1) & 3)),
            0,
        ),
        SAT => {
            let bits = id & 63;
            let unsigned = id & 64 != 0;
            let (v, q) = if id & 128 != 0 {
                media::saturate16(a, bits, unsigned)
            } else if unsigned {
                media::unsigned_sat(i64::from(a as i32), bits)
            } else {
                let (v, q) = media::signed_sat(i64::from(a as i32), bits);
                (v as u32, q)
            };
            (v, u32::from(q))
        }
        USAD => (media::usad8(a, b).wrapping_add(c), 0),
        DUAL => {
            let sum = media::dual_sum(a, b, id & 2 != 0, id & 1 != 0) + i64::from(c as i32);
            (sum as u32, u32::from(i64::from(sum as i32) != sum))
        }
        LONG | UMAAL => {
            let result = if id == UMAAL {
                media::umaal(a, b, c, d)
            } else {
                let acc = (u64::from(d) << 32) | u64::from(c);
                acc.wrapping_add_signed(media::dual_sum(a, b, id & 2 != 0, id & 1 != 0))
            };
            (result as u32, (result >> 32) as u32)
        }
        HIGH => (media::high_product(a, b, c, id & 1 != 0, id & 2 != 0), 0),
        _ => return super::helper_beyond(id, args),
    };
    Some((lo.into(), hi.into()))
}
