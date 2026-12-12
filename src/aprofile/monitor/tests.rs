use super::*;

const A: RequesterId = RequesterId(7);
const B: RequesterId = RequesterId(9);

#[test]
fn another_cores_store_breaks_a_mark_and_its_own_does_not() {
    let m = SharedMonitor::new(2);
    m.mark(A, 0x1004, 4);
    m.observe_store(A, 0x1008, 4);
    assert!(
        m.store_exclusive(A, 0x1004, 4),
        "a core's own store keeps its mark"
    );
    m.mark(A, 0x1004, 4);
    m.observe_store(B, 0x101c, 4);
    assert!(
        !m.store_exclusive(A, 0x1004, 4),
        "the other core's store in the granule broke it"
    );
}

#[test]
fn two_cores_racing_for_one_lock_word_get_one_winner() {
    // A: LDREX; B: LDREX, STREX (wins, and that store breaks A's mark);
    // A: STREX fails and retries.
    let m = SharedMonitor::new(2);
    m.mark(A, 0x2000, 4);
    m.mark(B, 0x2000, 4);
    assert!(m.store_exclusive(B, 0x2000, 4));
    m.observe_store(B, 0x2000, 4);
    assert!(!m.store_exclusive(A, 0x2000, 4));
}

#[test]
fn a_store_exclusive_consumes_the_mark() {
    let m = SharedMonitor::new(1);
    m.mark(A, 0x40, 4);
    assert!(m.store_exclusive(A, 0x40, 4));
    assert!(
        !m.store_exclusive(A, 0x40, 4),
        "no second success without a new mark"
    );
}

#[test]
fn a_mark_covers_its_granule_and_nothing_else() {
    let mut m = LocalMonitor::OPEN;
    assert!(!m.covers(0x1000));
    m.mark(0x1004);
    assert!(m.covers(0x1000));
    assert!(m.covers(0x101c));
    assert!(!m.covers(0x1020));
    m.clear();
    assert!(!m.covers(0x1004));
}

#[test]
fn a_released_slot_serves_the_next_core() {
    // One slot. Without the release, B never gets it and is treated as a
    // core alone — so A's store would not break B's mark and B's
    // store-exclusive would pass.
    let m = SharedMonitor::new(1);
    m.mark(A, 0x40, 4);
    m.release(A);
    m.mark(B, 0x40, 4);
    m.observe_store(A, 0x40, 4);
    assert!(
        !m.store_exclusive(B, 0x40, 4),
        "B holds the slot A gave back, so A's store broke its mark"
    );
}

#[test]
fn releasing_a_requester_that_holds_nothing_changes_nothing() {
    let m = SharedMonitor::new(1);
    m.mark(A, 0x40, 4);
    m.release(B);
    assert!(m.store_exclusive(A, 0x40, 4), "A's mark is still its own");
}
