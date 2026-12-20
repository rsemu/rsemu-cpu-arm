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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Timer {
    frequency: u32,
    divisor: u32,
    kernel: u32,
    ctl: [u64; 2],
    compare: [u64; 2],
}
impl Timer {
    pub(super) const fn new(frequency: u32, divisor: u32) -> Self {
        Self {
            frequency,
            divisor,
            kernel: 0,
            ctl: [0; 2],
            compare: [0; 2],
        }
    }
    pub(super) fn reset(&mut self) {
        *self = Self::new(self.frequency, self.divisor);
    }
    fn count(&self, cycles: u64) -> u64 {
        cycles / u64::from(self.divisor)
    }
    fn levels(&self, cycles: u64) -> u32 {
        if self.ctl[0] != 1 && self.ctl[1] != 1 {
            return 0;
        }
        let count = self.count(cycles);
        u32::from(timer_output(self.ctl[0], self.compare[0], count))
            | (u32::from(timer_output(self.ctl[1], self.compare[1], count)) << 1)
    }
    fn headroom(&self, cycles: u64) -> u64 {
        let e = |i: usize| {
            edge(
                self.ctl[i],
                self.compare[i],
                cycles,
                u64::from(self.divisor),
            )
        };
        e(0).min(e(1)).saturating_sub(cycles)
    }
    // PL0PTEN is bit 9, PL0VTEN bit 8. CNTKCTL itself is privileged.
    fn allowed(&self, i: usize, privileged: bool) -> bool {
        privileged || self.kernel & (1 << (9 - i)) != 0
    }

    pub(super) fn single(&mut self, cycles: u64, op: CpOp, write: Option<u32>) -> CpResult<u32> {
        let n = usize::from(op.crm & 1);
        let count = self.count(cycles);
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

    pub(super) fn direct_timer(&self, s: &State) -> bool {
        match (&self.timers, &s.timer) {
            (Some(out), Some(t)) => t.levels(s.cycles) & !out.routed() != 0,
            _ => false,
        }
    }
    pub(super) fn edge_room(&self, s: &State, budget: u64) -> u64 {
        match &s.timer {
            Some(t) => budget.min(t.headroom(s.cycles)),
            None => budget,
        }
    }

    pub(super) fn changed_timer(&self, s: &State) -> Option<(&Outputs, u32)> {
        let outputs = self.timers.as_ref()?;
        let mask = outputs.routed();
        if mask == 0 {
            return None;
        }
        let levels = s.timer.as_ref()?.levels(s.cycles) & mask;
        (levels != outputs.driven.load(Ordering::Relaxed)).then_some((outputs, levels))
    }

    pub(super) fn publish_timer(&self) {
        if let Some(out) = &self.timers {
            let levels = {
                let session = self.session.lock();
                let s = &session.state;
                s.timer.as_ref().map_or(0, |t| t.levels(s.cycles))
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
