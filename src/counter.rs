//! Where a core's generic-timer system count comes from, when it is not the
//! core's own.
//!
//! By default the count `CNTPCT_EL0` and `CNTVCT_EL0` read (and AArch32's
//! `CNTPCT` and `CNTVCT`) is derived from the core: its cycle counter divided
//! by the board's `cntdiv`, a pure function of the instructions it has
//! executed. That is what makes a run reproducible, and it is right for one
//! core. It is wrong for several that the guest believes share a clock: the
//! architecture's system counter is one counter for the whole system (Arm
//! DDI 0487 D11.1.2), and the threads of a user-mode process, each on a core
//! of its own, compare its readings with one another — a `clock_gettime`
//! answered from the counter on one thread and then on another must not go
//! backwards. Two cores counting their own cycles drift by however much one
//! has run and the other has not.
//!
//! So an embedder that needs one counter hands every core the same
//! [`CounterSource`] ([`a64::Cpu::attach_counter`],
//! [`aprofile::Arm::attach_counter`]). The core then reads the count from
//! the source and compares its timers against it, and its own cycle counter
//! goes on meaning what it meant.
//!
//! The crate reads no host clock. A source is the embedder's: an
//! [`AtomicU64`] it advances itself, which keeps a run deterministic, or a
//! [`ClockCounter`] over the host clock it hands in.
//!
//! [`a64::Cpu::attach_counter`]: crate::a64::Cpu::attach_counter
//! [`aprofile::Arm::attach_counter`]: crate::aprofile::Arm::attach_counter

use ::core::fmt;
#[cfg(target_has_atomic = "64")]
use alloc::sync::Arc;

#[cfg(target_has_atomic = "64")]
use rsemu_core::sched::HostClock;
#[cfg(target_has_atomic = "64")]
use rsemu_core::sync::{AtomicU64, Ordering};

/// A system counter several cores can share.
///
/// # Contract
///
/// - [`ticks`](CounterSource::ticks) never goes backwards. A guest subtracts
///   two readings and treats the difference as an interval.
/// - It is cheap and takes no lock a core could be holding: a core calls it
///   with its own execution lock held, on every counter read, on every
///   timer-register access, and while a timer is enabled at the start of
///   every run and every [`POLL`] cycles after.
/// - [`hz`](CounterSource::hz), when it answers, is the rate `ticks` counts
///   at and does not change while the source is attached.
pub trait CounterSource: Send + Sync + fmt::Debug {
    /// The count now.
    fn ticks(&self) -> u64;

    /// How many ticks make a second, if the source knows.
    ///
    /// A core with a source that answers reads this as its counter frequency
    /// (`CNTFRQ_EL0`, AArch32 `CNTFRQ`) for as long as the source is
    /// attached, so the guest's arithmetic on the count uses the rate the
    /// count has. `None`, the default, leaves the register as the board
    /// configured it or the guest wrote it, and it is then the embedder's to
    /// make the two agree.
    fn hz(&self) -> Option<u32> {
        None
    }
}

/// A plain shared cell: the embedder advances it, the cores read it.
///
/// The deterministic source. It has no rate of its own, so `CNTFRQ` stays
/// what the core's configuration says.
#[cfg(target_has_atomic = "64")]
impl CounterSource for AtomicU64 {
    #[inline]
    fn ticks(&self) -> u64 {
        self.load(Ordering::Relaxed)
    }
}

/// How many of its own cycles a core lets pass, at most, between two looks
/// at an attached source while one of its timers is enabled and unmasked.
///
/// A core cannot know when a count it does not produce will reach a
/// comparator, so it asks: at the start of every run, at every write of a
/// timer register, and then this often. With no timer enabled it does not
/// ask at all.
pub const POLL: u64 = 1024;

const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// A counter that follows a host clock at a fixed rate.
///
/// `ticks = clock.monotonic_nanos() * hz / 1e9 + offset`, with the product
/// taken in 128 bits. Every core given the same `ClockCounter` reads the
/// same count at the same instant, and the embedder can ask what the count
/// is at an instant of its own choosing ([`ticks_at`](ClockCounter::ticks_at))
/// to publish a time base that agrees with it.
///
/// The clock is whatever the embedder hands in: the host's monotonic clock
/// for a guest that should see time pass as the host does, or a clock the
/// embedder steps for a run that must repeat.
#[cfg(target_has_atomic = "64")]
pub struct ClockCounter {
    clock: Arc<dyn HostClock>,
    hz: u32,
    offset: AtomicU64,
}

#[cfg(target_has_atomic = "64")]
impl ClockCounter {
    /// A counter running at `hz` ticks a second of `clock`, reading zero at
    /// the clock's own zero.
    ///
    /// `hz` is 32 bits because the register that reports it is.
    #[must_use]
    pub fn new(clock: Arc<dyn HostClock>, hz: u32) -> ClockCounter {
        ClockCounter {
            clock,
            hz,
            offset: AtomicU64::new(0),
        }
    }

    /// The rate, in ticks a second.
    #[must_use]
    pub const fn hz(&self) -> u32 {
        self.hz
    }

    /// The clock this counter follows.
    #[must_use]
    pub fn clock(&self) -> &Arc<dyn HostClock> {
        &self.clock
    }

    #[inline]
    fn scaled(&self, nanos: u64) -> u64 {
        (u128::from(nanos) * u128::from(self.hz) / NANOS_PER_SECOND) as u64
    }

    /// The count at `nanos` on the clock.
    #[inline]
    #[must_use]
    pub fn ticks_at(&self, nanos: u64) -> u64 {
        self.scaled(nanos)
            .wrapping_add(self.offset.load(Ordering::Relaxed))
    }

    /// Make the count read `ticks` at `nanos` on the clock.
    ///
    /// For an embedder restoring a saved machine: the source is wiring and
    /// no core saves it, so the count a guest last saw is the embedder's to
    /// put back. Moving a counter backwards under a running guest breaks the
    /// trait's contract, so this is for before the cores run.
    pub fn set_at(&self, nanos: u64, ticks: u64) {
        self.offset
            .store(ticks.wrapping_sub(self.scaled(nanos)), Ordering::Relaxed);
    }
}

#[cfg(target_has_atomic = "64")]
impl CounterSource for ClockCounter {
    #[inline]
    fn ticks(&self) -> u64 {
        self.ticks_at(self.clock.monotonic_nanos())
    }

    fn hz(&self) -> Option<u32> {
        Some(self.hz)
    }
}

#[cfg(target_has_atomic = "64")]
impl fmt::Debug for ClockCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClockCounter")
            .field("hz", &self.hz)
            .field("offset", &self.offset.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, target_has_atomic = "64"))]
mod tests {
    use super::*;

    #[derive(Debug, Default)]
    struct Stepped(AtomicU64);
    impl HostClock for Stepped {
        fn monotonic_nanos(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn a_clock_counter_scales_without_overflow_and_keeps_its_offset() {
        let clock = Arc::new(Stepped::default());
        let counter = ClockCounter::new(clock.clone(), 62_500_000);
        assert_eq!(counter.ticks(), 0);
        assert_eq!(CounterSource::hz(&counter), Some(62_500_000));
        clock.0.store(1_000_000_000, Ordering::Relaxed);
        assert_eq!(counter.ticks(), 62_500_000);
        // A century of nanoseconds times the rate does not fit in 64 bits.
        let late = 100 * 365 * 86_400 * 1_000_000_000u64;
        clock.0.store(late, Ordering::Relaxed);
        assert_eq!(counter.ticks(), 100 * 365 * 86_400 * 62_500_000u64);
        counter.set_at(late, 7);
        assert_eq!(counter.ticks(), 7);
        assert_eq!(counter.ticks_at(late + 16), 8);
        clock.0.store(late + 1_000_000_000, Ordering::Relaxed);
        assert_eq!(counter.ticks(), 62_500_007);
    }

    #[test]
    fn a_cell_is_a_source_with_no_rate() {
        let cell = AtomicU64::new(5);
        assert_eq!(cell.ticks(), 5);
        assert_eq!(CounterSource::hz(&cell), None);
    }
}
