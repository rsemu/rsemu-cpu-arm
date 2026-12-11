@ The guest image the Security Extension unit tests run (`tztests.rs`).
@
@ Assembled with `arm-none-eabi-as -mcpu=cortex-m33 -mfpu=fpv5-sp-d16`
@ and embedded as bytes by `scripts/gen-tztests.sh`; this file is the source
@ of record. Layout, which the tests' SAU setup matches:
@
@   0x0000-0x2fff  Secure:   vector table, handlers, Secure programs
@   0x3000-0x30ff  Secure, Non-secure-callable: gateways
@   0x4000-0x5fff  Non-secure: vector table, handlers, programs, stack
@   0x6000-0x7fff  Secure:   data, stacks

        .syntax unified
        .cpu cortex-m33
        .thumb

        .section .text
        .org 0
s_vectors:
        .word 0x7000            @ MSP_S
        .word s_park + 1
        .word s_handler + 1     @ NMI
        .word s_handler + 1     @ HardFault
        .word s_handler + 1     @ MemManage
        .word s_handler + 1     @ BusFault
        .word s_handler + 1     @ UsageFault
        .word s_handler + 1     @ SecureFault
        .word 0, 0, 0
        .word s_svc + 1         @ SVCall
        .word 0, 0
        .word s_handler + 1     @ PendSV
        .word s_handler + 1     @ SysTick
        .rept 16
        .word s_irq + 1
        .endr

        .org 0x200
s_park: b .
s_handler:
        b .
s_irq:  movs r6, #0x66
        bx lr
s_svc:  movs r6, #0x77
        bx lr

        @ Call a Non-secure function and come back.
        .org 0x240
s_call_ns:
        ldr r0, =ns_func
        blxns r0
        movs r7, #0x55
        b .
        .ltorg

        @ The Secure side of a gateway: return to the Non-secure caller.
        .org 0x280
s_entry:
        movs r3, #0x22
        bxns lr

        @ A plain branch into Non-secure memory.
        .org 0x2a0
s_jump_ns:
        ldr r0, =ns_func + 1
        bx r0
        .ltorg

        @ The `_NS` special registers.
        .org 0x2c0
s_specials:
        ldr r0, =0x5800
        msr msp_ns, r0
        mrs r1, msp_ns
        movs r0, #1
        msr primask_ns, r0
        mrs r2, primask_ns
        mrs r3, control_ns
        b .
        .ltorg

        @ TT and TTA.
        .org 0x300
s_tt:   ldr r0, =0x4000
        tt r1, r0
        tta r2, r0
        ldr r0, =0x6000
        tt r3, r0
        ldr r0, =0x3000
        tt r4, r0
        b .
        .ltorg

        @ Spin with registers a Non-secure handler must not see.
        .org 0x340
s_spin: ldr r4, =0x44444444
        ldr r5, =0x55555555
        mov r11, r4
        b .
        .ltorg

        @ Secure floating point, then a call out.
        .org 0x380
s_fp_call:
        vmov s0, r1
        vmov s16, r1
        ldr r0, =ns_fp
        blxns r0
        b .
        .ltorg

        .org 0x3c0
s_vlstm:
        vmov s0, r1
        vlstm r2
        vlldm r2
        b .

        @ Gateways.
        .org 0x3000
veneer: sg
        b.w s_entry
not_a_gateway:
        movs r3, #0x33
        bx lr

        @ ---------------------------------------------------------------
        .org 0x4000
ns_vectors:
        .word 0x5800            @ MSP_NS
        .word ns_park + 1
        .word ns_handler + 1    @ NMI
        .word ns_handler + 1    @ HardFault
        .word ns_handler + 1    @ MemManage
        .word ns_handler + 1    @ BusFault
        .word ns_handler + 1    @ UsageFault
        .word 0
        .word 0, 0, 0
        .word ns_svc + 1        @ SVCall
        .word 0, 0
        .word ns_handler + 1    @ PendSV
        .word ns_handler + 1    @ SysTick
        .rept 16
        .word ns_irq + 1
        .endr

        .org 0x4200
ns_func:
        movs r1, #0x11
        bx lr
ns_park:
        b .
ns_handler:
        b .
ns_irq: movs r6, #0x99
        bx lr
ns_svc: movs r6, #0x88
        bx lr

        @ Call Secure code through the gateway.
        .org 0x4240
ns_call_gateway:
        ldr r2, =veneer + 1
        blx r2
        b .
        .ltorg

        @ Call Secure code that is not a gateway.
        .org 0x4260
ns_call_secure:
        ldr r2, =s_entry + 1
        blx r2
        b .
        .ltorg

        @ Call callable memory, but not at an SG.
        .org 0x4280
ns_call_not_sg:
        ldr r2, =not_a_gateway + 1
        blx r2
        b .
        .ltorg

        @ Read Secure memory.
        .org 0x42a0
ns_read_secure:
        ldr r2, =0x6000
        ldr r3, [r2]
        b .
        .ltorg

        @ What Non-secure state may not do.
        .org 0x42c0
ns_bxns:
        bxns lr
        .org 0x42d0
ns_tta: tta r1, r0
        .org 0x42e0
ns_specials:
        mrs r1, msp_ns
        mrs r2, control
        sg
        b .

        @ An interrupt handler that returns claiming to be Secure.
        .org 0x4300
ns_irq_forged:
        ldr r0, =0xfffffff9
        bx r0
        .ltorg

        @ An interrupt handler that damages the Secure frame's signature.
        .org 0x4320
ns_irq_plain:
        bx lr

        @ Floating point from Non-secure state.
        .org 0x4340
ns_fp:  vmov s1, r1
        bx lr

        .org 0x4380
ns_svc_call:
        svc 0
        b .
