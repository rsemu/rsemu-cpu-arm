use super::*;
use crate::ir::verify;

struct Words<'a> {
    base: u32,
    halves: &'a [u16],
}

impl InsnSource for Words<'_> {
    fn half(&mut self, addr: u32) -> Option<u16> {
        let i = addr.checked_sub(self.base)? / 2;
        self.halves.get(i as usize).copied()
    }
}

fn lifted(halves: &[u16]) -> Lifted {
    lift(
        Features::new(Arch::V7m, true),
        0x1000,
        0,
        false,
        &mut Words {
            base: 0x1000,
            halves,
        },
        MAX_INSNS,
    )
}

fn count(block: &Block, op: Opcode) -> usize {
    block.insts().iter().filter(|i| i.op == op).count()
}

#[test]
fn an_encoding_outside_the_subset_lifts_nothing_and_says_why() {
    // `SVC #0`.
    let out = lifted(&[0xdf00]);
    assert_eq!(out.insns, 0);
    assert_eq!(out.declined, Some("SVC"));
}

#[test]
fn every_instruction_charges_its_cycle_and_a_branch_its_refill() {
    // `MOVS r0, #1; ADDS r0, r0, #2; B .`
    let out = lifted(&[0x2001, 0x3002, 0xe7fe]);
    assert_eq!(out.insns, 3);
    verify(&out.block).expect("a lifted block verifies");
    let charged: u128 = out
        .block
        .insts()
        .iter()
        .filter(|i| i.op == Opcode::CHARGE)
        .map(|i| i.imm.expect("a charge carries its count").bits())
        .sum();
    assert_eq!(charged, 5, "three instructions and one taken branch");
}

#[test]
fn a_block_stops_in_front_of_what_it_declines() {
    // `MOVS r0, #1; CPSID i`.
    let out = lifted(&[0x2001, 0xb672]);
    assert_eq!(out.insns, 1);
    assert_eq!(out.declined, Some("CPS"));
    verify(&out.block).expect("a lifted block verifies");
}

#[test]
fn an_it_block_selects_its_moves_and_branches_around_its_loads() {
    // `IT EQ; MOVEQ r0, #1; ITT NE; LDRNE r1, [r2]; ADDNE r1, #1`.
    let out = lifted(&[0xbf08, 0x2001, 0xbf1c, 0x6811, 0x3101]);
    assert_eq!(out.insns, 5);
    verify(&out.block).expect("a lifted block verifies");
    assert!(count(&out.block, Opcode::MOVCOND) >= 2);
    assert!(count(&out.block, Opcode::BRCOND) >= 1);
}

#[test]
fn an_interworking_branch_has_a_deferred_exit() {
    // `BX lr`.
    let out = lifted(&[0x4770]);
    assert_eq!(out.insns, 1);
    verify(&out.block).expect("a lifted block verifies");
    assert!(
        out.block
            .marks()
            .iter()
            .any(|m| deferred_width(m.next_pc) == Some(2))
    );
}

#[test]
fn a_divide_by_zero_is_left_to_the_interpreter() {
    // `UDIV r0, r1, r2`.
    let out = lifted(&[0xfbb1, 0xf0f2]);
    assert_eq!(out.insns, 1);
    verify(&out.block).expect("a lifted block verifies");
    assert!(out.block.marks().iter().any(|m| m.next_pc == DECLINED));
    let refused = lift(
        Features::new(Arch::V7m, true).with_divide(false),
        0x1000,
        0,
        false,
        &mut Words {
            base: 0x1000,
            halves: &[0xfbb1, 0xf0f2],
        },
        MAX_INSNS,
    );
    assert_eq!(refused.insns, 0);
}

#[cfg(feature = "cpu-arm-v7m-fp")]
#[test]
fn floating_point_is_lifted_only_where_the_unit_owes_nothing() {
    // `VADD.F32 s0, s0, s1; VMOV r0, s0`.
    let code = [0xee30, 0x0a20, 0xee10, 0x0a10];
    let run = |features: Features, ready: bool| {
        lift(
            features,
            0x1000,
            0,
            ready,
            &mut Words {
                base: 0x1000,
                halves: &code,
            },
            MAX_INSNS,
        )
    };
    let fpu = Features::new(Arch::V7m, true).with_fp(true, false);
    let out = run(fpu, true);
    assert_eq!(out.insns, 2);
    verify(&out.block).expect("a lifted block verifies");
    assert!(
        out.block
            .insts()
            .iter()
            .any(|i| { i.op == Opcode::CALL_HELPER && crate::ir::helper_is_pure(i.aux) })
    );
    assert_eq!(out.block.key, key(0, true));
    for (features, ready, why) in [
        (fpu, false, "floating point not ready"),
        (
            fpu.with_helpers(false),
            true,
            "a helper the backend does not call",
        ),
        (
            Features::new(Arch::V7m, true),
            true,
            "floating point absent",
        ),
    ] {
        let out = run(features, ready);
        assert_eq!((out.insns, out.declined), (0, Some(why)));
    }
    // Without helpers the move is still lifted, and the block stops in
    // front of the arithmetic.
    let out = lift(
        fpu.with_helpers(false),
        0x1000,
        0,
        true,
        &mut Words {
            base: 0x1000,
            halves: &[0xee10, 0x0a10, 0xee30, 0x0a20],
        },
        MAX_INSNS,
    );
    assert_eq!(out.insns, 1);
}

#[test]
fn nothing_this_frontend_emits_but_a_divide_is_an_op_a_backend_refuses() {
    // A spread of the subset: data processing, shifts, loads, stores,
    // multiple transfers, multiplies, an IT block and a return.
    let out = lifted(&[
        0xb5f0, // push {r4-r7, lr}
        0x4604, // mov r4, r0
        0x0049, // lsls r1, r1, #1
        0xfa04, 0xf305, // lsl.w r3, r4, r5
        0x6808, // ldr r0, [r1]
        0x9001, // str r0, [sp, #4]
        0xfb00, 0xf101, // mul r1, r0, r1
        0xfba0, 0x2301, // umull r2, r3, r0, r1
        0x2800, // cmp r0, #0
        0xbf18, // it ne
        0x3001, // addne r0, #1
        0xfa90, 0xf0a0, // rbit r0, r0
        0xbdf0, // pop {r4-r7, pc}
    ]);
    verify(&out.block).expect("a lifted block verifies");
    assert_eq!(out.insns, 13);
    for inst in out.block.insts() {
        assert!(
            !matches!(
                inst.op,
                Opcode::ADDC
                    | Opcode::SUBB
                    | Opcode::CALL_HELPER
                    | Opcode::DIV_S
                    | Opcode::DIV_U
                    | Opcode::PHI
            ),
            "{} is not lowered by every backend",
            inst.op
        );
    }
}
