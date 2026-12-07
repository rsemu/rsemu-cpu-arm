@ The floating-point context across an exception between a VCMP and its
@ VMRS (issue #206): the body of the built corpus's `fp-context` test, and of
@ `tests/stm32_fp_context.rs` on the stm32f427 and stm32h743 boards. What it
@ checks, and the sources, are `corpus::FP_CONTEXT`'s documentation.
@
@ Needs the corpus prologue's contract (`conformance::PROLOGUE`): LOADC,
@ CHECK, CHECKF, HANDLER_PTR, and the `pass` and `fail` labels; and the
@ coprocessor enabled.
    .equ SEEN1,   0x20000100   @ FPSCR as a handler's first FP instruction saw it
    .equ SEEN2,   0x20000104   @ the same, for the second handler of a pair
    .equ COUNT,   0x20000108   @ handler entries
    .equ OUTER,   0x2000010c   @ check_s's verdict on a preempted handler's own registers
    .equ CFSRS,   0x20000110   @ CFSR as the BusFault handler found it
    .equ MANUAL,  0x20000114   @ nonzero: the thread sets CONTROL.FPCA itself

    @ Where (f) aims FPCAR: an address nothing answers. A board's prologue
    @ names its own.
    .ifndef LSP_BAD
    .equ LSP_BAD, 0x40000000
    .endif

    .equ THREAD_S,     0x41000000   @ S<k> = base + (k << 16), so S0 < S1
    .equ HANDLER_A_S,  0x42000000
    .equ HANDLER_B_S,  0x43000000
    .equ THREAD_FPSCR, 0x02400011   @ DN, RP, IXC, IOC
    .equ THREAD_AFTER, 0x82400011   @ ...after VCMP S0, S1: N
    .equ FPDSCR_VAL,   0x01c00000   @ FZ, RZ
    .equ A_AFTER,      0x20800000   @ handler A: RM, then VCMP S1, S0: C
    .equ B_AFTER,      0x63000000   @ handler B: DN FZ, then VCMP S0, S0: Z C

    b ctx_main

    @ Point HANDLER_PTR at \label. PC-relative, so the unlinked object needs
    @ no relocation. Clobbers r0 and r1.
    .macro SETH label
    adr r0, 9004f
    ldr r1, [r0]
    add r1, r1, r0
    LOADC r0, HANDLER_PTR
    str r1, [r0]
    b 9005f
    .align 2
9004:
    .word ((\label) - 9004b) | 1
9005:
    .endm

    @ Pend the interrupts in \mask. Clobbers r0 and r1.
    .macro PEND mask
    LOADC r0, 0xe000e200
    movs r1, #\mask
    str r1, [r0]
    .endm

    .macro BUMP
    LOADC r0, COUNT
    ldr r1, [r0]
    adds r1, r1, #1
    str r1, [r0]
    .endm

    @ FPSCR, as this handler's first floating-point instruction sees it.
    .macro SEEN slot
    vmrs r1, fpscr
    LOADC r0, \slot
    str r1, [r0]
    .endm

    @ Overwrite every register the thread's context has: S0-S15, the modes
    @ and the flags.
    .macro CLOBBER base, mode, cmp_a, cmp_b
    LOADC r3, \base
    bl set_s
    LOADC r2, \mode
    vmsr fpscr, r2
    vcmp.f32 \cmp_a, \cmp_b
    .endm
    .macro CLOBBER_A
    CLOBBER HANDLER_A_S, 0x00800000, s1, s0
    .endm
    .macro CLOBBER_B
    CLOBBER HANDLER_B_S, 0x03000000, s0, s0
    .endm

    .macro CHECKSLOT n, slot, val
    LOADC r0, \slot
    ldr r0, [r0]
    CHECK \n, r0, \val
    .endm

    @ S<k> = r3 + (k << 16). Clobbers r3.
set_s:
    .irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    vmov s\k, r3
    add r3, r3, #0x10000
    .endr
    bx lr

    @ r0 = 0 if S<k> == r3 + (k << 16) for every k and FPSCR == r2, else the
    @ index of the first that is not, plus one (17 for FPSCR). Clobbers r1
    @ and r3.
check_s:
    .irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    vmov r1, s\k
    cmp r1, r3
    itt ne
    movne r0, #(\k + 1)
    bxne lr
    add r3, r3, #0x10000
    .endr
    vmrs r1, fpscr
    cmp r1, r2
    itt ne
    movne r0, #17
    bxne lr
    movs r0, #0
    bx lr

    @ The thread's context, ending in the VCMP whose result is pending.
setup_ctx:
    LOADC r0, MANUAL
    ldr r0, [r0]
    cbz r0, 1f
    mrs r0, control
    orr r0, r0, #4
    msr control, r0
    isb
1:
    push {r4, lr}
    LOADC r3, THREAD_S
    bl set_s
    LOADC r2, THREAD_FPSCR
    vmsr fpscr, r2
    vcmp.f32 s0, s1
    pop {r4, pc}

    @ (a)
h_nofp:
    BUMP
    bx lr

    @ (b), and the second handler of every pair.
h_fp:
    push {r4, lr}
    SEEN SEEN1
    CLOBBER_A
    BUMP
    pop {r4, pc}

h_fp2:
    push {r4, lr}
    SEEN SEEN2
    CLOBBER_B
    BUMP
    pop {r4, pc}

    @ (c) Uses FP, is preempted by IRQ1 (h_fp2), then checks its own.
h_outer_fp:
    push {r4, lr}
    SEEN SEEN1
    CLOBBER_A
    SETH h_fp2
    PEND 2
    LOADC r3, HANDLER_A_S
    LOADC r2, A_AFTER
    bl check_s
    LOADC r1, OUTER
    str r0, [r1]
    BUMP
    pop {r4, pc}

    @ (c) Preempted by IRQ1 (h_fp2) first, then uses FP.
h_outer_late:
    push {r4, lr}
    SETH h_fp2
    PEND 2
    SEEN SEEN1
    CLOBBER_A
    BUMP
    pop {r4, pc}

    @ (d) Pend IRQ2, which cannot preempt and so tail-chains into h_fp2.
h_tc_nofp:
    push {r4, lr}
    SETH h_fp2
    PEND 4
    BUMP
    pop {r4, pc}

h_tc_fp:
    push {r4, lr}
    SEEN SEEN1
    CLOBBER_A
    SETH h_fp2
    PEND 4
    BUMP
    pop {r4, pc}

    @ (f) Aim FPCAR at nothing, then touch the FPU.
h_lsperr:
    push {r4, lr}
    SETH h_busfault
    LOADC r0, 0xe000ef38
    LOADC r1, LSP_BAD
    str r1, [r0]
    SEEN SEEN1
    BUMP
    pop {r4, pc}

h_busfault:
    LOADC r0, 0xe000ed28
    ldr r1, [r0]
    str r1, [r0]
    LOADC r0, CFSRS
    str r1, [r0]
    bx lr

    @ SysTick: count, and on odd ticks rewrite the FP registers.
h_tick:
    push {r4, lr}
    BUMP
    tst r1, #1
    beq 1f
    SEEN SEEN1
    CLOBBER_B
1:
    pop {r4, pc}

    .macro RESET_SLOTS
    LOADC r0, SEEN1
    LOADC r1, 0xdeadbeef
    str r1, [r0]
    str r1, [r0, #4]
    str r1, [r0, #12]
    movs r1, #0
    str r1, [r0, #8]
    str r1, [r0, #16]
    .endm

    @ Run \handler on an interrupt from \mask taken between the VCMP and
    @ its VMRS, and check the thread got everything back.
    .macro SCEN n, handler, mask
    RESET_SLOTS
    SETH \handler
    bl setup_ctx
    PEND \mask
    vmrs APSR_nzcv, fpscr
    CHECKF \n, 0x80000000
    LOADC r3, THREAD_S
    LOADC r2, THREAD_AFTER
    bl check_s
    CHECK (\n + 1), r0, 0
    .endm

    @ The whole matrix under one FPCCR configuration.
    .macro SUITE b, fpccr, manual, aspen, lazy, hseen
    LOADC r0, 0xe000ef34
    LOADC r1, \fpccr
    str r1, [r0]
    LOADC r0, MANUAL
    movs r1, #\manual
    str r1, [r0]

    @ (a)
    SCEN (\b + 0), h_nofp, 1
    CHECKSLOT (\b + 2), COUNT, 1
    @ (b)
    SCEN (\b + 3), h_fp, 1
    CHECKSLOT (\b + 5), SEEN1, \hseen
    @ (c), the preempted handler having used FP first
    SCEN (\b + 6), h_outer_fp, 1
    CHECKSLOT (\b + 8), COUNT, 2
    .if \aspen
    CHECKSLOT (\b + 9), SEEN1, \hseen
    CHECKSLOT (\b + 10), SEEN2, \hseen
    CHECKSLOT (\b + 11), OUTER, 0
    .endif
    @ (c), the preempting handler first to use it
    SCEN (\b + 12), h_outer_late, 1
    CHECKSLOT (\b + 14), COUNT, 2
    CHECKSLOT (\b + 15), SEEN2, \hseen
    .if \aspen
    CHECKSLOT (\b + 16), SEEN1, \hseen
    .endif
    @ (d), from a handler with no FP
    SCEN (\b + 17), h_tc_nofp, 1
    CHECKSLOT (\b + 19), COUNT, 2
    CHECKSLOT (\b + 20), SEEN2, \hseen
    @ (d), from one that used it
    SCEN (\b + 21), h_tc_fp, 1
    CHECKSLOT (\b + 23), COUNT, 2
    CHECKSLOT (\b + 24), SEEN1, \hseen
    .if \aspen
    CHECKSLOT (\b + 25), SEEN2, \hseen
    .endif
    @ (e)
    SCEN (\b + 26), h_fp, 3
    CHECKSLOT (\b + 28), COUNT, 2
    .if \aspen
    CHECKSLOT (\b + 29), SEEN1, \hseen
    .endif
    @ (f): the thread's registers are lost with the push, so only the
    @ fault is checked.
    .if \lazy
    RESET_SLOTS
    SETH h_lsperr
    bl setup_ctx
    PEND 1
    CHECKSLOT (\b + 30), CFSRS, 0x00002000
    CHECKSLOT (\b + 31), COUNT, 1
    .endif

    @ SysTick, asynchronously.
    RESET_SLOTS
    SETH h_tick
    bl setup_ctx
    LOADC r0, 0xe000e010
    movs r1, #97
    str r1, [r0, #4]
    str r1, [r0, #8]
    movs r1, #7
    str r1, [r0]
    movw r5, #600
1:
    vcmp.f32 s0, s1
    adds r6, r6, #1
    eor r7, r7, r6
    ror r7, r7, #3
    vmrs APSR_nzcv, fpscr
    blt 2f
    movs r0, #(\b + 32)
    b fail
2:
    vmrs r1, fpscr
    LOADC r2, THREAD_AFTER
    cmp r1, r2
    beq 3f
    movs r0, #(\b + 33)
    b fail
3:
    vmov r1, s15
    LOADC r2, (THREAD_S + (15 << 16))
    cmp r1, r2
    beq 4f
    movs r0, #(\b + 34)
    b fail
4:
    subs r5, r5, #1
    bne 1b
    LOADC r0, 0xe000e010
    movs r1, #0
    str r1, [r0]
    LOADC r3, THREAD_S
    LOADC r2, THREAD_AFTER
    bl check_s
    CHECK (\b + 35), r0, 0
    LOADC r0, COUNT
    ldr r0, [r0]
    cmp r0, #20
    bhs 5f
    movs r0, #(\b + 36)
    b fail
5:
    .if \aspen
    CHECKSLOT (\b + 37), SEEN1, \hseen
    .endif
    .endm

ctx_main:
    @ IRQ0 and IRQ2 at 0x80, IRQ1 at 0x40 (it preempts them); all three
    @ enabled. BusFault enabled, at its reset priority of 0.
    LOADC r0, 0xe000e400
    LOADC r1, 0x00804080
    str r1, [r0]
    LOADC r0, 0xe000e100
    movs r1, #7
    str r1, [r0]
    LOADC r0, 0xe000ed24
    ldr r1, [r0]
    orr r1, r1, #0x20000
    str r1, [r0]
    LOADC r0, 0xe000ef3c
    LOADC r1, FPDSCR_VAL
    str r1, [r0]

    SUITE 10, 0xc0000000, 0, 1, 1, FPDSCR_VAL
    SUITE 50, 0x80000000, 0, 1, 0, FPDSCR_VAL
    SUITE 90, 0x40000000, 1, 0, 1, THREAD_AFTER
    SUITE 130, 0x00000000, 1, 0, 0, THREAD_AFTER

    b pass
