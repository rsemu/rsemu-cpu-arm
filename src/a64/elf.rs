//! A minimal ELF64 reader, for loading conformance binaries into guest memory.
//!
//! `rustc --target aarch64-unknown-none` emits a statically linked ELF and
//! there is no way to ask it for a flat image, so running a built corpus needs
//! exactly three things out of the file: the machine it is for, the entry
//! point, and the `PT_LOAD` segments. That is what this reads. No relocation
//! processing, no dynamic linking, no section table — a bare-metal test binary
//! has none of it, and a reader that handled them would be code no test
//! exercises.
//!
//! # Why there are two of these in the tree
//!
//! `cpu/riscv/elf.rs` is the other, and it says in its own header that if a
//! second architecture needs an ELF loader "the two should be merged
//! deliberately rather than by one reaching into the other". This is that
//! second architecture, and this file is deliberately *not* that merge:
//! `ROADMAP.md` §6.1.1's rule is to let duplication become real and visible and
//! then extract against two working consumers, rather than to guess at the
//! seam with one. The two now exist and disagree in exactly two places — the
//! machine check, and the symbol table, which that one needs and this one does
//! not. That is the evidence a merge would be built on.
//!
//! `no_std + alloc`: the parser takes a byte slice and never touches a
//! filesystem, so the same code loads an image a browser handed us.
//!
//! # Sources
//!
//! The ELF specification (System V ABI, generic ABI plus the AArch64
//! processor supplement). Field offsets are transcribed from `Elf64_Ehdr` and
//! `Elf64_Phdr`.

use ::core::fmt;
use alloc::vec::Vec;

/// The `e_machine` value the AArch64 supplement assigns.
pub(super) const EM_AARCH64: u16 = 183;

/// `PT_LOAD`.
const PT_LOAD: u32 = 1;

/// Why an ELF file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ElfError {
    /// The file does not start with `\x7fELF`.
    NotElf,
    /// The file is not 64-bit. A `rustc` AArch64 image always is.
    NotElf64(u8),
    /// The file is big-endian.
    BigEndian,
    /// The file is for another architecture.
    NotAarch64(u16),
    /// A header or a segment runs off the end of the file.
    Truncated(&'static str),
}

impl fmt::Display for ElfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ElfError::NotElf => f.write_str("not an ELF file"),
            ElfError::NotElf64(c) => write!(f, "ELF class {c} is not 64-bit"),
            ElfError::BigEndian => f.write_str("big-endian ELF; A64 images are little-endian"),
            ElfError::NotAarch64(m) => write!(f, "ELF machine {m} is not AArch64 ({EM_AARCH64})"),
            ElfError::Truncated(what) => write!(f, "truncated ELF: {what} runs off the end"),
        }
    }
}

/// One loadable segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Segment {
    /// Where to load it.
    ///
    /// `p_paddr`, not `p_vaddr`: a bare-metal image runs with the MMU off, and
    /// the physical address is the one the bus will see. For the images this
    /// loads the two are equal — but taking the virtual one would be a bug
    /// waiting for the first linker script that separates them.
    pub addr: u64,
    /// The bytes from the file.
    pub bytes: Vec<u8>,
    /// How much memory it occupies, which is at least `bytes.len()`: the
    /// excess is `.bss` and must be zeroed.
    pub mem_len: u64,
}

/// The parts of an ELF file a conformance run needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Elf {
    /// The entry point.
    pub entry: u64,
    /// The loadable segments, in file order.
    pub segments: Vec<Segment>,
}

/// Read a little-endian value out of `bytes` at `at`.
fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

impl Elf {
    /// Parse an ELF64 AArch64 image.
    ///
    /// # Errors
    ///
    /// If it is not one, or if a header runs off the end of the file.
    pub(super) fn parse(bytes: &[u8]) -> Result<Elf, ElfError> {
        if bytes.len() < 64 || bytes[..4] != *b"\x7fELF" {
            return Err(ElfError::NotElf);
        }
        if bytes[4] != 2 {
            return Err(ElfError::NotElf64(bytes[4]));
        }
        if bytes[5] != 1 {
            return Err(ElfError::BigEndian);
        }
        let machine = u16_at(bytes, 18).ok_or(ElfError::Truncated("e_machine"))?;
        if machine != EM_AARCH64 {
            return Err(ElfError::NotAarch64(machine));
        }
        let entry = u64_at(bytes, 24).ok_or(ElfError::Truncated("e_entry"))?;
        let phoff = u64_at(bytes, 32).ok_or(ElfError::Truncated("e_phoff"))? as usize;
        let phentsize = u16_at(bytes, 54).ok_or(ElfError::Truncated("e_phentsize"))? as usize;
        let phnum = u16_at(bytes, 56).ok_or(ElfError::Truncated("e_phnum"))? as usize;

        let mut segments = Vec::new();
        for i in 0..phnum {
            let at = phoff + i * phentsize;
            let kind = u32_at(bytes, at).ok_or(ElfError::Truncated("p_type"))?;
            if kind != PT_LOAD {
                continue;
            }
            let offset = u64_at(bytes, at + 8).ok_or(ElfError::Truncated("p_offset"))? as usize;
            let paddr = u64_at(bytes, at + 24).ok_or(ElfError::Truncated("p_paddr"))?;
            let filesz = u64_at(bytes, at + 32).ok_or(ElfError::Truncated("p_filesz"))? as usize;
            let memsz = u64_at(bytes, at + 40).ok_or(ElfError::Truncated("p_memsz"))?;
            let data = bytes
                .get(offset..offset + filesz)
                .ok_or(ElfError::Truncated("a segment"))?;
            segments.push(Segment {
                addr: paddr,
                bytes: data.to_vec(),
                mem_len: memsz,
            });
        }
        Ok(Elf { entry, segments })
    }
}

#[cfg(test)]
mod tests;
