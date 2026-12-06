use super::*;
use alloc::vec;

/// Build a minimal ELF64 AArch64 file with one `PT_LOAD` segment, so the
/// parser is tested against bytes rather than against a file that has to
/// be built first.
fn image(machine: u16, class: u8, endian: u8) -> Vec<u8> {
    let mut out = vec![0u8; 64 + 56 + 4];
    out[..4].copy_from_slice(b"\x7fELF");
    out[4] = class;
    out[5] = endian;
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&machine.to_le_bytes());
    out[24..32].copy_from_slice(&0x4000_0000u64.to_le_bytes()); // e_entry
    out[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    out[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    out[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    let ph = 64;
    out[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    out[ph + 8..ph + 16].copy_from_slice(&(64u64 + 56).to_le_bytes()); // p_offset
    out[ph + 16..ph + 24].copy_from_slice(&0x4000_0000u64.to_le_bytes()); // p_vaddr
    out[ph + 24..ph + 32].copy_from_slice(&0x4000_0000u64.to_le_bytes()); // p_paddr
    out[ph + 32..ph + 40].copy_from_slice(&4u64.to_le_bytes()); // p_filesz
    out[ph + 40..ph + 48].copy_from_slice(&16u64.to_le_bytes()); // p_memsz
    out[64 + 56..].copy_from_slice(&0xd503_201fu32.to_le_bytes()); // nop
    out
}

#[test]
fn a_load_segment_comes_back_with_its_physical_address() {
    let elf = Elf::parse(&image(EM_AARCH64, 2, 1)).unwrap();
    assert_eq!(elf.entry, 0x4000_0000);
    assert_eq!(elf.segments.len(), 1);
    let seg = &elf.segments[0];
    assert_eq!(seg.addr, 0x4000_0000);
    assert_eq!(seg.bytes, 0xd503_201fu32.to_le_bytes());
    // `p_memsz` exceeds `p_filesz`: the rest is `.bss` and the caller
    // zeroes it, which is why both numbers survive parsing.
    assert_eq!(seg.mem_len, 16);
}

#[test]
fn an_image_for_another_machine_is_refused() {
    // 243 is RISC-V, which is exactly the mistake worth catching: the two
    // corpora live under the same testdata root.
    assert_eq!(
        Elf::parse(&image(243, 2, 1)),
        Err(ElfError::NotAarch64(243))
    );
    assert_eq!(
        Elf::parse(&image(EM_AARCH64, 1, 1)),
        Err(ElfError::NotElf64(1))
    );
    assert_eq!(
        Elf::parse(&image(EM_AARCH64, 2, 2)),
        Err(ElfError::BigEndian)
    );
    assert_eq!(Elf::parse(b"not an elf"), Err(ElfError::NotElf));
}

#[test]
fn a_truncated_segment_is_an_error_rather_than_a_panic() {
    let mut bytes = image(EM_AARCH64, 2, 1);
    bytes.truncate(64 + 56 + 2);
    assert_eq!(Elf::parse(&bytes), Err(ElfError::Truncated("a segment")));
}
