//! An observer sees logical operations without touching the bus itself.

use super::*;
use crate::v7m::observe::{Event, Observer};
use rsemu_core::sync::{AtomicBool, Mutex};

#[derive(Default)]
struct Receiver {
    off: AtomicBool,
    events: Mutex<Vec<Event>>,
}

impl Observer for Receiver {
    fn active(&self) -> bool {
        !self.off.load(Ordering::Relaxed)
    }

    fn observe(&self, event: Event) {
        self.events.lock().push(event);
    }
}

fn listen(cpu: &ArmV7m) -> Arc<Receiver> {
    let receiver = Arc::new(Receiver::default());
    cpu.set_observer(Some(receiver.clone()));
    receiver
}

#[test]
fn reports_both_thumb_widths_and_successful_transfers_once() {
    let h = Harness::with_counter(
        Config::CORTEX_M4,
        &[
            0x6001, 0x6802, // STR r1,[r0] and LDR r2,[r0]
            0x7019, 0x781a, // STRB r1,[r3] and LDRB r2,[r3]
            0xf3bf, 0x8f5f, // DMB
            0x2100, 0xd100, 0xd000, // MOVS r1,#0, BNE not taken, BEQ taken
        ],
    );
    h.cpu.set_reg(0, COUNTER);
    h.cpu.set_reg(1, 0x7654_3210);
    h.cpu.set_reg(3, SRAM);
    let rx = listen(&h.cpu);
    assert_eq!(h.cpu.disassemble(ENTRY, 8).len(), 8);
    assert!(rx.events.lock().is_empty());
    for _ in 0..8 {
        h.cpu.step();
    }
    assert_eq!(h.cpu.pc(), ENTRY + 20);
    let counter = h.counter.unwrap();
    assert_eq!(counter.writes.load(Ordering::Relaxed), 1);
    assert_eq!(counter.reads.load(Ordering::Relaxed), 1);
    let events = rx.events.lock();
    assert_eq!(events.len(), 12);
    for (i, address, width, value, write) in [
        (1, COUNTER, Width::U32, 0x7654_3210, true),
        (3, COUNTER, Width::U32, 0x7654_3210, false),
        (5, SRAM, Width::U8, 0x10, true),
        (7, SRAM, Width::U8, 0x10, false),
    ] {
        assert_eq!(
            events[i],
            Event::Data {
                exception: Exception::THREAD,
                address,
                width,
                value,
                write
            }
        );
    }
    assert_eq!(
        events[8],
        Event::Instruction {
            exception: Exception::THREAD,
            pc: ENTRY + 8,
            first: 0xf3bf,
            second: Some(0x8f5f),
            conditional_branch: false
        }
    );
    assert!(events[10..].iter().all(|event| matches!(
        event,
        Event::Instruction {
            conditional_branch: true,
            second: None,
            ..
        }
    )));
}

#[test]
fn exceptions_report_context_and_omit_hardware_frame_transfers() {
    let h = Harness::m4(&[0xdf00, 0x6801]); // SVC and a faulting LDR
    h.set_word(11 * 4, 0x301);
    h.set_word(0x300, 0x4770_681a); // LDR r2,[r3] and BX lr
    h.cpu.set_reg(0, 0x1000_0000);
    h.cpu.set_reg(3, SRAM);
    let rx = listen(&h.cpu);
    for _ in 0..4 {
        h.cpu.step();
    }
    let events = rx.events.lock();
    assert_eq!(events.len(), 7);
    assert_eq!(events[1], Event::Exception(Exception::SVCALL));
    assert!(matches!(
        events[3],
        Event::Data {
            address: SRAM,
            exception: Exception::SVCALL,
            ..
        }
    ));
    assert!(matches!(
        events[5],
        Event::Instruction {
            exception: Exception::THREAD,
            first: 0x6801,
            ..
        }
    ));
    assert_eq!(events[6], Event::Exception(Exception::HARD_FAULT));
}

#[test]
fn active_loops_cannot_skip_and_the_receiver_can_be_disabled_or_removed() {
    let h = Harness::m4(&[0xe7fe]);
    h.cpu.set_idle_skip(true);
    let rx = listen(&h.cpu);
    let before = h.cpu.cycles();
    assert_eq!(h.cpu.run_budget(3000), 3000);
    assert_eq!(h.cpu.cycles() - before, 3000);
    assert_eq!(rx.events.lock().len(), 1000);
    assert_eq!(h.cpu.idle_skip(300), 0);
    rx.off.store(true, Ordering::Relaxed);
    assert_eq!(h.cpu.run_budget(3000), 3000);
    assert!(h.cpu.idle_stats().1 > 0);
    assert_eq!(rx.events.lock().len(), 1000);
    rx.off.store(false, Ordering::Relaxed);
    h.cpu.run_budget_with_self_branch(300, |_| true, |_| {});
    assert_eq!(rx.events.lock().len(), 1100);
    h.cpu.set_observer(None);
    h.cpu.step();
    assert_eq!(rx.events.lock().len(), 1100);
}

#[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
#[test]
fn attaching_to_a_translated_cpu_observes_every_instruction() {
    let h = Harness::m4(&[0x3001, 0xe7fd]); // ADDS r0,#1 and repeat
    let cpu = ArmV7m::new(Config::CORTEX_M4).with_engine(Engine::Jit);
    cpu.attach_space(h.cpu.space().unwrap());
    cpu.step();
    cpu.run_budget(400);
    let rx = listen(&cpu);
    cpu.run_budget(400);
    assert_eq!(rx.events.lock().len(), 200);
    cpu.set_observer(None);
    cpu.run_budget(400);
    assert_eq!(cpu.reg(0), 300);
    assert_eq!(rx.events.lock().len(), 200);
}
