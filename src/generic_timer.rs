//! The AArch64 and AArch32 Generic Timer use the same signed comparison,
//! mask and deadline arithmetic (Arm DDI 0487 D11).

/// The `CNTP_CTL_EL0` and `CNTV_CTL_EL0` bits.
///
/// DDI 0487 D11.2.4. `ISTATUS` is **read-only and computed**: it is the answer
/// to a comparison against the counter, not a latch, so a timer whose
/// comparator a guest moves past the count stops asserting on the same
/// instruction rather than on the next write to the register.
pub mod cntctl {
    /// The timer is enabled.
    pub const ENABLE: u64 = 1 << 0;
    /// The timer's output is masked. Note the polarity: set means *masked*,
    /// which is the opposite of `ENABLE` and is a standing source of
    /// off-by-inversion in timer drivers.
    pub const IMASK: u64 = 1 << 1;
    /// The timer condition is met. Read-only.
    pub const ISTATUS: u64 = 1 << 2;
    /// The bits a guest may write.
    pub const WRITABLE: u64 = ENABLE | IMASK;
}

/// Whether a timer with comparator `cval` has reached its deadline at `count`.
///
/// DDI 0487 D11.2.4 states the comparison as `Count - CompareValue >= 0` in
/// **signed 64-bit** arithmetic, and the wording is load-bearing: an unsigned
/// `count >= cval` gets every deadline that wraps the counter wrong, and a
/// guest that sets a comparator just below the wrap point would see its timer
/// fire immediately and then never again. The subtraction wraps and the
/// *result* is read as signed, which makes the comparison a statement about
/// the distance between two points rather than about their order.
#[inline]
#[must_use]
pub const fn timer_condition_met(cval: u64, count: u64) -> bool {
    count.wrapping_sub(cval) as i64 >= 0
}

/// What a `CNT{P,V}_CTL_EL0` read reports, with `ISTATUS` filled in.
///
/// `ISTATUS` reads as zero while `ENABLE` is clear, whatever the comparator
/// says — the architecture is explicit, and it is why a disabled timer cannot
/// be polled for "would it have fired".
#[inline]
#[must_use]
pub const fn timer_ctl(ctl: u64, cval: u64, count: u64) -> u64 {
    let stored = ctl & cntctl::WRITABLE;
    if stored & cntctl::ENABLE != 0 && timer_condition_met(cval, count) {
        stored | cntctl::ISTATUS
    } else {
        stored
    }
}

/// Whether a timer is asserting its interrupt output.
///
/// `ENABLE && ISTATUS && !IMASK` — all three, which is the whole of the
/// timer's outward behaviour.
#[inline]
#[must_use]
pub const fn timer_output(ctl: u64, cval: u64, count: u64) -> bool {
    let live = timer_ctl(ctl, cval, count);
    live & cntctl::ISTATUS != 0 && live & cntctl::IMASK == 0
}

pub(crate) const fn edge(ctl: u64, cval: u64, cycles: u64, div: u64) -> u64 {
    let stored = ctl & cntctl::WRITABLE;
    if stored & cntctl::ENABLE == 0 || stored & cntctl::IMASK != 0 {
        return u64::MAX;
    }
    let count = cycles / div;
    let flips_at = if timer_condition_met(cval, count) {
        cval.wrapping_add(1 << 63)
    } else {
        cval
    };
    if flips_at <= count {
        return u64::MAX;
    }
    match flips_at.checked_mul(div) {
        Some(at) => at,
        None => u64::MAX,
    }
}
