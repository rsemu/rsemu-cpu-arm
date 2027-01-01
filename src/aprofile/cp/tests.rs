use super::*;

#[test]
fn the_stub_answers_the_id_registers_and_remembers_control() {
    let cp = Cp15Stub::default();
    let id = CpOp {
        cp: 15,
        opc1: 0,
        crd: 0,
        crn: 0,
        crm: 0,
        opc2: 0,
        privileged: true,
    };
    assert_eq!(cp.mrc(id), Ok(Cp15Stub::ARM926EJS_ID));

    let control = CpOp { crn: 1, ..id };
    assert_eq!(cp.mcr(control, 1 << 13), Ok(CpEffect::NONE));
    assert_eq!(cp.mrc(control), Ok(1 << 13));
    assert!(cp.regime().high_vectors);
    assert!(
        !cp.regime().translating,
        "the stub is honest about having no page tables"
    );
}

#[test]
fn wait_for_interrupt_asks_the_core_to_halt() {
    let cp = Cp15Stub::default();
    let wfi = CpOp {
        cp: 15,
        opc1: 0,
        crd: 0,
        crn: 7,
        crm: 0,
        opc2: 4,
        privileged: true,
    };
    assert_eq!(cp.mcr(wfi, 0), Ok(CpEffect::HALT));
}

#[test]
fn another_coprocessor_number_is_not_this_ones_business() {
    let cp = Cp15Stub::default();
    let op = CpOp {
        cp: 14,
        opc1: 0,
        crd: 0,
        crn: 0,
        crm: 0,
        opc2: 0,
        privileged: true,
    };
    assert_eq!(cp.mrc(op), Err(CpFault::Undefined));
}

/// Physical memory that refuses everything: a flat MMU never reads it.
#[derive(Debug)]
struct NoMem;

impl PhysMem for NoMem {
    fn read_u32(&self, _at: Pa) -> Option<u32> {
        None
    }
}

#[test]
fn a_flat_mmu_translates_nothing_and_faults_never() {
    let mmu = FlatMmu::new();
    assert_eq!(
        mmu.translate(&NoMem, Va(0xdead_beef), AccessKind::Read, false),
        Ok(Pa(0xdead_beef))
    );
    assert_eq!(mmu.regime(), Regime::FLAT);
}

#[test]
fn a_flat_mmu_carries_the_cores_two_straps() {
    let mmu = FlatMmu {
        high_vectors: true,
        alignment_faults: true,
    };
    let regime = mmu.regime();
    assert!(regime.high_vectors);
    assert!(regime.alignment_faults);
    assert!(!regime.translating, "a strap is not a page table");
}

#[test]
fn fault_status_packs_the_domain_above_the_status() {
    assert_eq!(Fault::EXTERNAL.to_fsr(), 0b1000);
    assert_eq!(Fault::PERMISSION_PAGE.in_domain(3).to_fsr(), 0x3f);
    assert_eq!(Fault::DOMAIN_SECTION.in_domain(15).to_fsr(), 0xf9);
}

#[test]
fn the_v7_status_puts_fs4_in_bit_ten_and_keeps_the_v5_values() {
    // Every v5 constant is below 0x10, so the v7 encoding of it is the v5
    // one: the two formats agree wherever both define a value.
    for fault in [
        Fault::ALIGNMENT,
        Fault::TRANSLATION_SECTION,
        Fault::PERMISSION_PAGE.in_domain(3),
        Fault::EXTERNAL_L2.in_domain(7),
    ] {
        assert_eq!(fault.to_fsr_v7(), fault.to_fsr());
    }
    assert_eq!(Fault::ACCESS_FLAG_PAGE.to_fsr_v7(), 0b0110);
    let wide = Fault {
        status: 0b1_0110,
        domain: 0,
    };
    assert_eq!(wide.to_fsr_v7(), (1 << 10) | 0b0110);
}

#[test]
fn the_tlb_answers_what_it_was_told_and_only_that() {
    let mut tlb = Tlb::new();
    tlb.insert(AccessKind::Read, Va(0x0001_2345), true, Pa(0x8000_0345));

    // The same kibibyte, the same privilege: a hit, with the offset kept.
    assert_eq!(
        tlb.lookup(AccessKind::Read, Va(0x0001_2345), true),
        Some(Pa(0x8000_0345))
    );
    assert_eq!(
        tlb.lookup(AccessKind::Read, Va(0x0001_2000), true),
        Some(Pa(0x8000_0000)),
        "another byte of the same kibibyte translates through the same entry"
    );

    // A different access kind, a different privilege, and the kibibyte
    // next door are all misses: each would need its own walk.
    assert_eq!(tlb.lookup(AccessKind::Write, Va(0x0001_2345), true), None);
    assert_eq!(tlb.lookup(AccessKind::Read, Va(0x0001_2345), false), None);
    assert_eq!(tlb.lookup(AccessKind::Read, Va(0x0001_2800), true), None);
}

#[test]
fn tlb_size_controls_collisions_and_rollback_in_each_set() {
    assert_eq!(Tlb::new().entries(), TLB_ENTRIES);
    for n in [0, 1, 128, 257, 4095, 8192, usize::MAX] {
        assert!(Tlb::with_entries(n).is_none());
    }
    for n in [256, 512, 1024, 2048, 4096] {
        let mut tlb = Tlb::with_entries(n).unwrap();
        let high = Va(((n - 1) << TLB_PAGE_BITS) as u32);
        let alias = Va(high.0 + ((n << TLB_PAGE_BITS) as u32));
        for kind in [AccessKind::Read, AccessKind::Write, AccessKind::Fetch] {
            tlb.insert(kind, high, false, Pa(0x4000));
            tlb.insert(kind, Va(0), false, Pa(0x8000));
            let old = tlb.replaced_by(kind, alias);
            tlb.insert(kind, alias, true, Pa(0x9000));
            assert_eq!(tlb.lookup(kind, high, false), None);
            assert_eq!(tlb.lookup(kind, alias, true), Some(Pa(0x9000)));
            tlb.put_back(old);
            assert_eq!(tlb.lookup(kind, high, false), Some(Pa(0x4000)));
            assert_eq!(tlb.lookup(kind, alias, true), None);
            assert_eq!(tlb.lookup(kind, Va(0), false), Some(Pa(0x8000)));
        }
    }
}

#[test]
fn a_tiny_page_does_not_answer_for_its_neighbours() {
    // The bug this granularity exists to prevent: with a 4 KiB key, the
    // second kibibyte of a 4 KiB region would hit the first one's entry.
    let mut tlb = Tlb::new();
    tlb.insert(AccessKind::Read, Va(0x0000_0000), true, Pa(0x1000_0000));
    assert_eq!(tlb.lookup(AccessKind::Read, Va(0x0000_0400), true), None);
}

#[test]
fn either_generation_moving_empties_the_tlb() {
    for (generation, topology) in [(1u32, 0u64), (0, 1)] {
        let mut tlb = Tlb::new();
        tlb.sync(0, 0);
        tlb.insert(AccessKind::Fetch, Va(0x4000), true, Pa(0x9000));
        assert!(tlb.lookup(AccessKind::Fetch, Va(0x4000), true).is_some());

        tlb.sync(generation, topology);
        assert_eq!(
            tlb.lookup(AccessKind::Fetch, Va(0x4000), true),
            None,
            "generation {generation}, topology {topology} left a stale entry"
        );

        // And a sync that changes nothing keeps what is there.
        tlb.insert(AccessKind::Fetch, Va(0x4000), true, Pa(0x9000));
        tlb.sync(generation, topology);
        assert!(tlb.lookup(AccessKind::Fetch, Va(0x4000), true).is_some());
    }
}

#[test]
fn the_tlb_counts_its_hits_and_misses() {
    let mut tlb = Tlb::new();
    assert_eq!(tlb.lookup(AccessKind::Read, Va(0), true), None);
    tlb.insert(AccessKind::Read, Va(0), true, Pa(0));
    assert!(tlb.lookup(AccessKind::Read, Va(0), true).is_some());
    assert_eq!(tlb.stats(), (1, 1));
    tlb.flush();
    assert_eq!(tlb.stats(), (0, 0));
    assert_eq!(tlb.lookup(AccessKind::Read, Va(0), true), None);
}

#[test]
fn no_entry_outlives_its_epoch_however_the_epoch_ended() {
    // The epoch's share of a tag is computed when the epoch changes, not
    // per lookup, so every way of changing it has to recompute it: a
    // flush, the MMU's generation, the topology's.
    let mut tlb = Tlb::new();
    let (mut generation, mut topology) = (0u32, 0u64);
    tlb.sync(generation, topology);
    for round in 0..3_000u32 {
        for kind in [AccessKind::Fetch, AccessKind::Read, AccessKind::Write] {
            tlb.insert(kind, Va(0x4000), true, Pa(round << 10));
            assert_eq!(tlb.lookup(kind, Va(0x4000), true), Some(Pa(round << 10)));
        }
        match round % 3 {
            0 => tlb.flush(),
            1 => {
                generation += 1;
                tlb.sync(generation, topology);
            }
            _ => {
                topology += 1;
                tlb.sync(generation, topology);
            }
        }
        for kind in [AccessKind::Fetch, AccessKind::Read, AccessKind::Write] {
            assert_eq!(tlb.lookup(kind, Va(0x4000), true), None, "round {round}");
        }
    }
}
