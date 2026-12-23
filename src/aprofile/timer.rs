//! AArch32 Generic Timer. The EL1 physical and virtual counters share
//! the machine clock, with no EL2 offset. The CP15 encodings are in
//! DDI 0500D tables 4-136 and 4-137 and chapter 10, and the access
//! rules in DDI 0601, AArch32 CNTKCTL and CNT{P,V}_{CTL,CVAL,TVAL}.
//! An output wired into a controller stops being a direct IRQ.

use super::{
    Arm, Error, Level, Ordering, Result, State,
    cp::{CpFault, CpOp, CpResult},
};
use crate::generic_timer::edge;
pub use crate::generic_timer::{cntctl, timer_condition_met, timer_ctl, timer_output};
use rsemu_core::state::{ChunkReader, ChunkWriter, Sink, Source};
use rsemu_core::sync::{AtomicU32, Mutex};
use rsemu_core::wire::WireSource;

/// The two outputs and the cycles they hold for: `levels` is what
/// [`Timer::compute`] answers at every cycle count `c` with
/// `c - from < span`.
///
/// The outputs are a function of the two comparators and the count, and the
/// run loop asks for them at every instruction boundary. Between two
/// register writes they change only where the count crosses a comparator,
/// so the answer is kept with the cycle it next changes on -- the next
/// event -- and the division and the two signed comparisons are done again
/// only past it, after a write, or when the cycle count is moved from
/// outside (a reset, a snapshot).
///
/// It is derived state: never saved, emptied by everything that writes a
/// register, and no part of what two timers are compared by -- two cores at
/// the same architectural state have filled it at different cycles if their
/// budgets were cut differently.
#[derive(Debug, Clone, Copy)]
struct Held {
    from: u64,
    span: u64,
    levels: u32,
}

impl Held {
    /// Holds for no cycle: the next question computes.
    const NONE: Held = Held {
        from: 0,
        span: 0,
        levels: 0,
    };
}

impl PartialEq for Held {
    fn eq(&self, _: &Held) -> bool {
        true
    }
}

impl Eq for Held {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Timer {
    frequency: u32,
    divisor: u32,
    kernel: u32,
    ctl: [u64; 2],
    compare: [u64; 2],
    held: Held,
}
impl Timer {
    pub(super) const fn new(frequency: u32, divisor: u32) -> Self {
        Self {
            frequency,
            divisor,
            kernel: 0,
            ctl: [0; 2],
            compare: [0; 2],
            held: Held::NONE,
        }
    }
    pub(super) fn reset(&mut self) {
        *self = Self::new(self.frequency, self.divisor);
    }
    fn count(&self, cycles: u64) -> u64 {
        cycles / u64::from(self.divisor)
    }
    /// The two outputs at `cycles`, from the registers.
    fn compute(&self, cycles: u64) -> u32 {
        if self.ctl[0] != 1 && self.ctl[1] != 1 {
            return 0;
        }
        let count = self.count(cycles);
        u32::from(timer_output(self.ctl[0], self.compare[0], count))
            | (u32::from(timer_output(self.ctl[1], self.compare[1], count)) << 1)
    }
    /// The two outputs at `cycles`: [`compute`](Self::compute), remembered
    /// until the cycle it next changes on.
    #[inline]
    fn levels(&mut self, cycles: u64) -> u32 {
        if cycles.wrapping_sub(self.held.from) < self.held.span {
            return self.held.levels;
        }
        self.refill(cycles)
    }
    /// Work the outputs out at `cycles` and how long they hold.
    ///
    /// They hold until the first cycle either comparator's output flips on,
    /// which is what [`edge`] names for an enabled, unmasked timer; a
    /// disabled or masked one drives nothing whatever the count. That cycle
    /// is past `cycles`, so the span is empty only on the last cycle a
    /// 64-bit count has, where every question computes.
    #[cold]
    #[inline(never)]
    fn refill(&mut self, cycles: u64) -> u32 {
        let e = |i: usize| {
            edge(
                self.ctl[i],
                self.compare[i],
                cycles,
                u64::from(self.divisor),
            )
        };
        let levels = self.compute(cycles);
        self.held = Held {
            from: cycles,
            span: e(0).min(e(1)).saturating_sub(cycles),
            levels,
        };
        levels
    }
    /// The cycles from `cycles` to the next change of either output.
    #[inline]
    fn headroom(&mut self, cycles: u64) -> u64 {
        self.levels(cycles);
        self.held.span - cycles.wrapping_sub(self.held.from)
    }
    // PL0PTEN is bit 9, PL0VTEN bit 8. CNTKCTL itself is privileged.
    fn allowed(&self, i: usize, privileged: bool) -> bool {
        privileged || self.kernel & (1 << (9 - i)) != 0
    }

    pub(super) fn single(&mut self, cycles: u64, op: CpOp, write: Option<u32>) -> CpResult<u32> {
        let n = usize::from(op.crm & 1);
        let count = self.count(cycles);
        if write.is_some() {
            self.held = Held::NONE;
        }
        match (op.opc1, op.crm, op.opc2) {
            (0, 0, 0) => {
                if let Some(value) = write {
                    if !op.privileged {
                        return Err(CpFault::Undefined);
                    }
                    self.frequency = value;
                } else if !op.privileged && self.kernel & 3 == 0 {
                    return Err(CpFault::Undefined);
                }
                Ok(self.frequency)
            }
            (0, 1, 0) if op.privileged => {
                if let Some(value) = write {
                    self.kernel = value & 0x303;
                }
                Ok(self.kernel)
            }
            (0, 2 | 3, 0) if self.allowed(n, op.privileged) => {
                if let Some(value) = write {
                    self.compare[n] = count.wrapping_add_signed(i64::from(value as i32));
                }
                Ok(self.compare[n].wrapping_sub(count) as u32)
            }
            (0, 2 | 3, 1) if self.allowed(n, op.privileged) => {
                if let Some(value) = write {
                    self.ctl[n] = u64::from(value) & cntctl::WRITABLE;
                }
                Ok(timer_ctl(self.ctl[n], self.compare[n], count) as u32)
            }
            _ => Err(CpFault::Undefined),
        }
    }
    pub(super) fn pair(
        &mut self,
        cycles: u64,
        opc: u8,
        privileged: bool,
        write: Option<u64>,
    ) -> CpResult<u64> {
        let n = usize::from(opc & 1);
        if write.is_some() {
            self.held = Held::NONE;
        }
        match opc {
            0 | 1 if write.is_none() && (privileged || self.kernel & (1 << n) != 0) => {
                Ok(self.count(cycles))
            }
            2 | 3 if self.allowed(n, privileged) => {
                if let Some(value) = write {
                    self.compare[n] = value;
                }
                Ok(self.compare[n])
            }
            _ => Err(CpFault::Undefined),
        }
    }
    pub(super) fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        w.write_u32(self.frequency)?;
        w.write_u32(self.kernel)?;
        for n in 0..2 {
            w.write_u64(self.ctl[n])?;
            w.write_u64(self.compare[n])?;
        }
        Ok(())
    }
    pub(super) fn load(&mut self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.frequency = r.read_u32()?;
        self.kernel = r.read_u32()? & 0x303;
        for n in 0..2 {
            self.ctl[n] = r.read_u64()? & cntctl::WRITABLE;
            self.compare[n] = r.read_u64()?;
        }
        self.held = Held::NONE;
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Outputs {
    initial: Timer,
    route: AtomicU32,
    driven: AtomicU32,
    wires: Mutex<[Option<WireSource>; 2]>,
}

impl Outputs {
    pub(super) fn new(frequency: u32, divisor: u32) -> Self {
        Self {
            initial: Timer::new(frequency, divisor),
            route: AtomicU32::new(0),
            driven: AtomicU32::new(0),
            wires: Mutex::new([None, None]),
        }
    }
    pub(super) fn initial(&self) -> Timer {
        self.initial
    }
    pub(super) fn connect(&self, port: &str, source: WireSource) -> Result<()> {
        let i = match port {
            "cntp" => 0,
            "cntv" => 1,
            _ => {
                return Err(Error::Property(alloc::format!(
                    "unknown ARM timer output {port}"
                )));
            }
        };
        self.wires.lock()[i] = Some(source);
        self.route.fetch_or(1 << i, Ordering::Relaxed);
        Ok(())
    }
    pub(super) fn drive(&self, levels: u32) {
        self.driven.store(levels, Ordering::Relaxed);
        let wires = self.wires.lock().clone();
        for (i, wire) in wires.iter().enumerate() {
            if let Some(wire) = wire {
                wire.set(Level::from_bool(levels & (1 << i) != 0));
            }
        }
    }
    fn routed(&self) -> u32 {
        self.route.load(Ordering::Relaxed)
    }
}

impl Arm {
    /// Configure the AArch32 system counter. The frequency is the reset
    /// CNTFRQ value in Hz. The counter advances once per divisor core ticks.
    ///
    /// # Errors
    /// Requires a Cortex-A53 AArch32 core and two nonzero values.
    pub fn with_counter(mut self, frequency: u32, divisor: u32) -> Result<Self> {
        if frequency == 0 || divisor == 0 || self.timers.is_none() {
            return Err(Error::Property(
                "cntfrq and cntdiv must be nonzero and need cortex-a53-a32".into(),
            ));
        }
        let outputs = Outputs::new(frequency, divisor);
        self.session.get_mut().state.timer = Some(outputs.initial());
        self.timers = Some(outputs);
        Ok(self)
    }

    /// Whether a comparator wired straight to this core's IRQ is asserting.
    ///
    /// Asked before every instruction, so it is the remembered levels and
    /// one load of the routing mask.
    #[inline]
    pub(super) fn direct_timer(&self, s: &mut State) -> bool {
        let cycles = s.cycles;
        match (&self.timers, &mut s.timer) {
            (Some(out), Some(t)) => t.levels(cycles) & !out.routed() != 0,
            _ => false,
        }
    }
    /// `budget`, or the cycles to the next change of a comparator's output
    /// if that is sooner: where a chain of translated blocks has to end for
    /// the interrupt to be taken on the instruction the interpreter takes
    /// it on.
    #[inline]
    pub(super) fn edge_room(&self, s: &mut State, budget: u64) -> u64 {
        let cycles = s.cycles;
        match &mut s.timer {
            Some(t) => budget.min(t.headroom(cycles)),
            None => budget,
        }
    }

    #[inline]
    pub(super) fn changed_timer(&self, s: &mut State) -> Option<(&Outputs, u32)> {
        let outputs = self.timers.as_ref()?;
        let mask = outputs.routed();
        if mask == 0 {
            return None;
        }
        let cycles = s.cycles;
        let levels = s.timer.as_mut()?.levels(cycles) & mask;
        (levels != outputs.driven.load(Ordering::Relaxed)).then_some((outputs, levels))
    }

    pub(super) fn publish_timer(&self) {
        if let Some(out) = &self.timers {
            let levels = {
                let session = self.session.lock();
                let s = &session.state;
                s.timer.as_ref().map_or(0, |t| t.compute(s.cycles))
            };
            out.drive(levels & out.routed());
        }
    }
    pub(super) fn idle_skip(&self, s: &mut State, budget: u64) -> u64 {
        let mut skip = budget;
        if s.timer.is_some() {
            let (irq, fiq) = self.lines.snapshot();
            if irq
                || fiq
                || self.direct_timer(s)
                || self.changed_timer(s).is_some()
                || self.lines.reset.load(Ordering::Acquire)
                || self.lines.event.load(Ordering::Acquire)
            {
                return 0;
            }
            skip = self.edge_room(s, budget);
        }
        s.cycles = s.cycles.wrapping_add(skip);
        skip
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The remembered levels are the computed ones at every cycle, and the
    /// room to the next edge is the two comparators' own, whatever order the
    /// questions and the register writes come in.
    #[test]
    fn the_held_levels_are_the_computed_ones_at_every_cycle() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let privileged = |crm: u8, opc2: u8| CpOp {
            cp: 15,
            opc1: 0,
            crd: 0,
            crn: 14,
            crm,
            opc2,
            privileged: true,
        };
        for divisor in [1u32, 2, 52, 1000] {
            let mut timer = Timer::new(1_000_000, divisor);
            // Near zero, across a comparator set by hand, and at the top of
            // the counter where a deadline wraps.
            for base in [0u64, 1 << 40, u64::MAX - (1 << 20)] {
                let mut cycles = base;
                for round in 0..20_000u32 {
                    match next() % 64 {
                        0 => {
                            // CNTx_TVAL: a deadline a few counts either side.
                            let tval = (next() % 64) as u32 as i32 - 16;
                            let crm = 2 + (next() % 2) as u8;
                            timer
                                .single(cycles, privileged(crm, 0), Some(tval as u32))
                                .unwrap();
                        }
                        1 => {
                            let ctl = (next() % 4) as u32;
                            let crm = 2 + (next() % 2) as u8;
                            timer.single(cycles, privileged(crm, 1), Some(ctl)).unwrap();
                        }
                        2 => {
                            // CNTx_CVAL, anywhere on the circle now and then.
                            let count = cycles / u64::from(divisor);
                            let cval = match next() % 4 {
                                0 => next(),
                                1 => count.wrapping_add(1 << 63).wrapping_sub(next() % 8),
                                _ => count.wrapping_add(next() % 32),
                            };
                            let opc = 2 + (next() % 2) as u8;
                            timer.pair(cycles, opc, true, Some(cval)).unwrap();
                        }
                        3 => {
                            // The count moved from outside: a restored state.
                            cycles = base.wrapping_add(next() % 4096);
                        }
                        _ => {}
                    }
                    let want = timer.compute(cycles);
                    let room = {
                        let e = |i: usize| {
                            edge(timer.ctl[i], timer.compare[i], cycles, u64::from(divisor))
                        };
                        e(0).min(e(1)).saturating_sub(cycles)
                    };
                    assert_eq!(timer.levels(cycles), want, "round {round} at {cycles}");
                    assert_eq!(timer.headroom(cycles), room, "round {round} at {cycles}");
                    // An edge is ahead of the cycle it is asked at, short of
                    // the last cycle there is.
                    assert!(room > 0 || cycles == u64::MAX);
                    // Up to the edge, onto it and past it.
                    let step = match next() % 8 {
                        0 => room,
                        1 => room.saturating_sub(1),
                        2 => room.saturating_add(1),
                        _ => next() % (3 * u64::from(divisor)),
                    };
                    cycles = cycles.saturating_add(step.min(1 << 16));
                }
            }
        }
    }
}
