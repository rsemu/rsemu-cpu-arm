use super::*;
use alloc::vec;
use alloc::vec::Vec;

/// A flat physical memory for the walker to read tables out of.
struct Ram(Vec<u8>);

impl Ram {
    fn put(&mut self, addr: u64, value: u64) {
        let at = addr as usize;
        self.0[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
}

impl ReadDescriptor for Ram {
    fn read_descriptor(&mut self, addr: u64) -> Option<u64> {
        let at = addr as usize;
        let slice = self.0.get(at..at + 8)?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(slice);
        Some(u64::from_le_bytes(bytes))
    }
}

/// A 39-bit-VA regime — the one Linux uses on a 4 KiB-granule kernel —
/// with a three-level walk mapping virtual 0 to physical 0x4000.
///
/// `T0SZ = 25` gives 39 bits of input, `ceil((39 - 12) / 9) == 3` levels,
/// so the walk starts at level 1.
fn three_level(leaf_attrs: u64) -> (SysRegs, Ram) {
    let mut ram = Ram(vec![0; 0x8000]);
    // Level 1 at 0x1000 -> level 2 at 0x2000 -> level 3 at 0x3000.
    ram.put(0x1000, 0x2000 | desc::VALID | desc::TABLE);
    ram.put(0x2000, 0x3000 | desc::VALID | desc::TABLE);
    ram.put(0x3000, 0x4000 | desc::VALID | desc::TABLE | leaf_attrs);
    let mut regs = SysRegs::new();
    regs.sctlr |= sctlr::M;
    regs.ttbr0 = 0x1000;
    regs.tcr = 25 | (25 << 16) | (0b10u64 << 30);
    (regs, ram)
}

#[test]
fn a_three_level_walk_reaches_the_page() {
    let (regs, mut ram) = three_level(desc::AF);
    let t = translate(&regs, &mut ram, 0x123, Access::Load, El::El1).unwrap();
    assert_eq!(t.pa, 0x4123);
    // Global by default: no nG bit was set.
    assert_eq!(t.asid, None);
}

#[test]
fn a_clear_access_flag_faults_at_the_leaf_level() {
    let (regs, mut ram) = three_level(0);
    let err = translate(&regs, &mut ram, 0, Access::Load, El::El1).unwrap_err();
    assert_eq!(err, Fault::AccessFlag(3));
    // 0b001000 | 3
    assert_eq!(err.dfsc(), 0b001011);
}

#[test]
fn ap_bits_are_enforced_at_both_levels() {
    // AP = 0b00: EL1 read/write, EL0 nothing.
    let (regs, mut ram) = three_level(desc::AF);
    assert!(translate(&regs, &mut ram, 0, Access::Store, El::El1).is_ok());
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Load, El::El0).unwrap_err(),
        Fault::Permission(3)
    );
    // AP = 0b10: read-only at EL1.
    let (regs, mut ram) = three_level(desc::AF | (2 << desc::AP_SHIFT));
    assert!(translate(&regs, &mut ram, 0, Access::Load, El::El1).is_ok());
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Store, El::El1).unwrap_err(),
        Fault::Permission(3)
    );
    // AP = 0b01: read/write at both.
    let (regs, mut ram) = three_level(desc::AF | (1 << desc::AP_SHIFT));
    assert!(translate(&regs, &mut ram, 0, Access::Store, El::El0).is_ok());
}

#[test]
fn a_table_descriptor_can_only_remove_permission() {
    let (regs, mut ram) = three_level(desc::AF | (1 << desc::AP_SHIFT));
    // The leaf grants EL0 read/write; APTable = 0b10 on the level-2
    // descriptor makes the whole subtree read-only.
    ram.put(
        0x2000,
        0x3000 | desc::VALID | desc::TABLE | (2u64 << desc::AP_TABLE_SHIFT),
    );
    assert!(translate(&regs, &mut ram, 0, Access::Load, El::El0).is_ok());
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Store, El::El0).unwrap_err(),
        Fault::Permission(3)
    );
    // And UXNTable removes execution from it.
    ram.put(0x2000, 0x3000 | desc::VALID | desc::TABLE | desc::UXN_TABLE);
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Fetch, El::El0).unwrap_err(),
        Fault::Permission(3)
    );
}

/// DDI 0487C.a table D4-32: `APTable[1:0] = 01` is "Access at EL0 not
/// permitted, regardless of permissions in subsequent levels of lookup",
/// and the walk applies it as `ap<1> AND NOT(ap_table<0>)`. It used to be
/// OR-ed into `AP[1]`, where a set bit *grants* EL0 access — so the
/// restriction opened every page beneath it instead.
#[test]
fn aptable_bit_zero_takes_el0_access_away_rather_than_granting_it() {
    let el0_only_table = 0x3000 | desc::VALID | desc::TABLE | (1u64 << desc::AP_TABLE_SHIFT);
    // A leaf EL0 may read and write, under a table that says it may not.
    let (regs, mut ram) = three_level(desc::AF | (1 << desc::AP_SHIFT));
    ram.put(0x2000, el0_only_table);
    for kind in [Access::Load, Access::Store] {
        assert_eq!(
            translate(&regs, &mut ram, 0, kind, El::El0).unwrap_err(),
            Fault::Permission(3),
            "{kind:?}"
        );
        assert!(translate(&regs, &mut ram, 0, kind, El::El1).is_ok());
    }
    // A privileged-only leaf under the same table stays privileged-only.
    let (regs, mut ram) = three_level(desc::AF);
    ram.put(0x2000, el0_only_table);
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Load, El::El0).unwrap_err(),
        Fault::Permission(3)
    );
    // Both bits: read-only for EL1 as well.
    ram.put(
        0x2000,
        0x3000 | desc::VALID | desc::TABLE | (3u64 << desc::AP_TABLE_SHIFT),
    );
    assert!(translate(&regs, &mut ram, 0, Access::Load, El::El1).is_ok());
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Store, El::El1).unwrap_err(),
        Fault::Permission(3)
    );
}

/// DDI 0487C.a table D4-34, row `UXN = 0`, `PXN = 0`, `AP[2:1] = 00`:
/// "R, W, Executable" from the higher level and "Executable" from EL0 —
/// execute-only user memory. `AArch64.CheckPermission()` decides a fetch
/// on the execute-never term alone.
#[test]
fn el0_may_execute_a_page_it_may_not_read() {
    let (regs, mut ram) = three_level(desc::AF);
    assert!(translate(&regs, &mut ram, 0, Access::Fetch, El::El0).is_ok());
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Load, El::El0).unwrap_err(),
        Fault::Permission(3)
    );
    // `UXN` is what stops it.
    let (regs, mut ram) = three_level(desc::AF | desc::UXN);
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Fetch, El::El0).unwrap_err(),
        Fault::Permission(3)
    );
}

/// DDI 0487C.a table D4-34, note c: "Not executable, because AArch64
/// execution treats all regions writable at EL0 as being PXN" — with
/// `PXN` clear and `WXN` clear.
#[test]
fn el1_never_executes_a_page_el0_may_write() {
    let (regs, mut ram) = three_level(desc::AF | (1 << desc::AP_SHIFT));
    assert_eq!(regs.sctlr & sctlr::WXN, 0);
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Fetch, El::El1).unwrap_err(),
        Fault::Permission(3)
    );
    // EL0 itself may, and EL1 may once EL0 can only read it.
    assert!(translate(&regs, &mut ram, 0, Access::Fetch, El::El0).is_ok());
    let (regs, mut ram) = three_level(desc::AF | (3 << desc::AP_SHIFT));
    assert!(translate(&regs, &mut ram, 0, Access::Fetch, El::El1).is_ok());
}

#[test]
fn wxn_makes_a_writable_page_execute_never() {
    let (mut regs, mut ram) = three_level(desc::AF);
    assert!(translate(&regs, &mut ram, 0, Access::Fetch, El::El1).is_ok());
    regs.sctlr |= sctlr::WXN;
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Fetch, El::El1).unwrap_err(),
        Fault::Permission(3)
    );
}

#[test]
fn a_block_descriptor_ends_the_walk_early() {
    let mut ram = Ram(vec![0; 0x8000]);
    // Level 1 -> level 2; the level-2 entry is a 2 MiB block.
    ram.put(0x1000, 0x2000 | desc::VALID | desc::TABLE);
    ram.put(0x2000, 0x40_0000 | desc::VALID | desc::AF);
    let mut regs = SysRegs::new();
    regs.sctlr |= sctlr::M;
    regs.ttbr0 = 0x1000;
    regs.tcr = 25 | (25 << 16) | (0b10u64 << 30);
    let t = translate(&regs, &mut ram, 0x1_2345, Access::Load, El::El1).unwrap();
    assert_eq!(t.pa, 0x40_0000 + 0x1_2345);
}

#[test]
fn the_high_half_uses_ttbr1() {
    let (mut regs, mut ram) = three_level(desc::AF);
    regs.ttbr1 = 0x1000;
    regs.ttbr0 = 0;
    // 39-bit T1SZ: the high half starts at 0xffff_ff80_0000_0000.
    let va = 0xffff_ff80_0000_0000;
    assert_eq!(
        translate(&regs, &mut ram, va, Access::Load, El::El1)
            .unwrap()
            .pa,
        0x4000
    );
    // The hole between the halves translates nothing.
    assert_eq!(
        translate(
            &regs,
            &mut ram,
            0x0000_8000_0000_0000,
            Access::Load,
            El::El1
        )
        .unwrap_err(),
        Fault::Translation(0)
    );
}

#[test]
fn epd_disables_a_half() {
    let (mut regs, mut ram) = three_level(desc::AF);
    regs.tcr |= 1 << 7; // EPD0
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Load, El::El1).unwrap_err(),
        Fault::Translation(0)
    );
}

#[test]
fn an_unimplemented_granule_faults_rather_than_guessing() {
    let (mut regs, mut ram) = three_level(desc::AF);
    // TG0 = 0b01 is the 64 KiB granule, which this core does not have.
    regs.tcr |= 0b01 << 14;
    assert_eq!(
        translate(&regs, &mut ram, 0, Access::Load, El::El1).unwrap_err(),
        Fault::Translation(0)
    );
}

#[test]
fn a_four_level_walk_starts_at_level_zero() {
    let mut ram = Ram(vec![0; 0x8000]);
    ram.put(0x1000, 0x2000 | desc::VALID | desc::TABLE);
    ram.put(0x2000, 0x3000 | desc::VALID | desc::TABLE);
    ram.put(0x3000, 0x4000 | desc::VALID | desc::TABLE);
    ram.put(0x4000, 0x5000 | desc::VALID | desc::TABLE | desc::AF);
    let mut regs = SysRegs::new();
    regs.sctlr |= sctlr::M;
    regs.ttbr0 = 0x1000;
    // T0SZ = 16: 48 bits of input, four levels.
    regs.tcr = 16 | (16 << 16) | (0b10u64 << 30);
    assert_eq!(
        translate(&regs, &mut ram, 0xabc, Access::Load, El::El1)
            .unwrap()
            .pa,
        0x5abc
    );
}

#[test]
fn the_debug_walk_ignores_permissions_and_the_access_flag() {
    // No AF, and no EL0 access: an ordinary translate refuses both.
    let (regs, mut ram) = three_level(0);
    assert!(translate(&regs, &mut ram, 0x10, Access::Load, El::El0).is_err());
    assert_eq!(translate_debug(&regs, &mut ram, 0x10), Some(0x4010));
}

#[test]
fn the_debug_walk_is_the_identity_with_the_mmu_off() {
    let mut regs = SysRegs::new();
    regs.sctlr = 0;
    let mut ram = Ram(vec![0; 0x100]);
    assert_eq!(
        translate_debug(&regs, &mut ram, 0xdead_beef),
        Some(0xdead_beef)
    );
}

/// A hit is a hit on the page, the address space, the exception level and
/// the generation — all four, compared, not hashed together.
///
/// The tag used to be `(generation << 40) ^ vpn * K ^ (asid << 2) ^ el`.
/// A product fills all sixty-four bits, so the generation was not "in
/// the high bits" of anything: two pages whose numbers agree in their low
/// forty bits have products that differ only above bit 40, and a
/// generation that differs by exactly that amount cancels it. The pair
/// below is a user page and the kernel page with the same low bits —
/// `0x0000_0000_0123_4000` and `0xffff_0000_0123_4000` — which share a
/// slot, and the old tag answered the second with the first's frame.
#[test]
fn a_lookup_compares_every_field_of_the_tag() {
    let mut tlb = Tlb::new();
    let user = 0x1234u64;
    let kernel = user | (0xfff << 40);
    // `(0xfff << 40) * K`, shifted back down: the generation distance at
    // which the old hash made the two indistinguishable.
    let distance = (0xfffu64.wrapping_mul(0x9e37_79b9_7f4a_7c15)) & 0xff_ffff;
    tlb.insert(Access::Load, user, 0, El::El1, 0, 0x4000);
    assert_eq!(tlb.lookup(Access::Load, user, 0, El::El1, 0), Some(0x4000));
    assert_eq!(
        tlb.lookup(Access::Load, kernel, 0, El::El1, distance),
        None,
        "another page, in another generation"
    );
    // Generations 2^24 apart were the same generation, too.
    assert_eq!(tlb.lookup(Access::Load, user, 0, El::El1, 1 << 24), None);
    // And each field on its own still separates.
    assert_eq!(tlb.lookup(Access::Load, user, 1, El::El1, 0), None);
    assert_eq!(tlb.lookup(Access::Load, user, 0, El::El0, 0), None);
    assert_eq!(
        tlb.lookup(Access::Load, user | (1 << 8), 0, El::El1, 0),
        None
    );
    assert_eq!(tlb.lookup(Access::Store, user, 0, El::El1, 0), None);
}

#[test]
fn the_generation_invalidates_every_entry_at_once() {
    let mut tlb = Tlb::new();
    tlb.insert(Access::Load, 1, 0, El::El1, 0, 0x4000);
    assert_eq!(tlb.lookup(Access::Load, 1, 0, El::El1, 0), Some(0x4000));
    assert_eq!(tlb.lookup(Access::Load, 1, 0, El::El1, 1), None);
    // And a different exception level is a different entry.
    assert_eq!(tlb.lookup(Access::Load, 1, 0, El::El0, 0), None);
}

#[test]
fn branch_addr_sign_extends_from_bit_55_only_where_an_instruction_tag_is_ignored() {
    const TBI0: u64 = 1 << 37;
    const TBI1: u64 = 1 << 38;
    const TBID0: u64 = 1 << 51;
    const TBID1: u64 = 1 << 52;
    let low = 0x5a00_0000_0040_0000_u64;
    let high = 0x5aff_ff80_0040_0000_u64;
    // DDI 0487 `AArch64.BranchAddr()`: the low half comes out with zeros
    // above bit 55, the high half with ones, each under its own `TBIn`.
    assert_eq!(branch_addr(low, TBI0, false), 0x0000_0000_0040_0000);
    assert_eq!(branch_addr(high, TBI1, false), 0xffff_ff80_0040_0000);
    assert_eq!(
        branch_addr(low, TBI1, false),
        low,
        "TBI1 is not the low half's"
    );
    assert_eq!(
        branch_addr(high, TBI0, false),
        high,
        "TBI0 is not the high half's"
    );
    // `TBIDn` keeps the tag of an instruction address, on a FEAT_PAuth part.
    assert_eq!(branch_addr(low, TBI0 | TBID0, true), low);
    assert_eq!(branch_addr(high, TBI1 | TBID1, true), high);
    assert_eq!(
        branch_addr(low, TBI0 | TBID0, false),
        0x40_0000,
        "RES0 without"
    );
    // A canonical address is unchanged whatever `TCR_EL1` says.
    for tcr in [0, TBI0, TBI1, TBI0 | TBI1, TBI0 | TBID0] {
        for va in [0x40_0000, 0xffff_ff80_0040_0000] {
            assert_eq!(branch_addr(va, tcr, true), va);
            assert_eq!(sign_extend_55(va), va);
        }
    }
}
