//! The A-profile dispatcher. Only a plain executable span and a translation
//! already resident in the instruction TLB can supply a block. A walk, fault,
//! device fetch or transition through flat_fetch gets its exact interpreter
//! step. Blocks never span more than one 1 KiB TLB entry.
//!
//! These operations change no interrupt mask and no mode, and the only
//! memory they reach is plain RAM. Thus the only observable work between
//! their boundaries is charging cycles. Anything else returns to the
//! interpreter at its own PC. The one piece of execution state a block
//! changes is `CPSR.T`, at an interworking exit: it is a slot, the next
//! block is admitted for the state it holds, and it is published with the
//! registers.
//!
//! A source guard checks the exact instructions on every dispatch, including
//! entries chained from other blocks. Rewrites via aliases, DMA, debugger or
//! snapshot load all get a fresh translation key. Direct self-links are local
//! to a run that reaches no device, which cannot run another bus master.
//!
//! Within one run the guard is asked once a block rather than once an
//! entry. A run is one call of the dispatcher: it makes no access but a
//! block's own loads and stores, to plain RAM through translations already
//! in the TLB, so nothing can change an instruction or where its address
//! maps except a store the run itself makes -- and every one of those comes
//! through here. A source the guard has passed is stamped with the run, and
//! a later entry to it in the same run is taken on the stamp. A store into
//! a page that holds stamped code starts a new stamp, so every source is
//! checked again before it is entered. The pages are kept as a set of hash
//! bits; a collision costs a recheck and nothing else. This is what makes a
//! call, a return or a switch -- an exit to an address the block computed,
//! which no link can be patched for -- cheap enough to be worth a block.
//!
//! # Loads and stores
//!
//! A block's access is served here only when it is the interpreter's plainest
//! case: naturally aligned, translated by an entry already in the TLB (or
//! with translation off), and landing in plain memory. Then a load is the
//! read the interpreter makes and a store is what the interpreter's
//! `Exec::store_at` does once the address is known: the write, and the
//! global monitor told of it. Every other access — a TLB miss, a permission or
//! alignment fault, an unaligned access that the part splits into bytes, a
//! device, a hole — is refused before anything has happened: the block stops
//! at the boundary in front of the instruction, with what that instruction
//! had been charged taken back, and the interpreter executes it whole, walk,
//! abort and all. An instruction that makes several accesses may have made
//! the first of them by then; they were to plain RAM, so making them again
//! changes nothing.
//!
//! A store into the instructions of the block that is running ends the run
//! at the next boundary, so the next dispatch's source guard sees it. No
//! block runs while an access watch is attached, or with `CPSR.E` set.

use super::{AccessKind, Endian, Exec, Ordering, Va, Width, psr};
use crate::aprofile::{Engine, Lines, cp::TLB_PAGE_BITS, lift};
use alloc::boxed::Box;
use alloc::vec::Vec;
use rsemu_core::error::{BusError, Result};
use rsemu_core::space::{AccessSpan, AddressSpace, EntryKind, FlatTarget, MemResult, Perms};
use rsemu_ir::{InsnStart, IrHost, MemOp, RegSlot, Stretch};
use rsemu_jit::{
    BlockCache, Dispatcher, Entry, Epoch, FastMem, Frontend, SlotPlan, SlotStorePlan, Stop,
    StoreLog, TickPlan, Translation,
};

const SLOTS: usize = 8192;
const CHAIN: usize = 256;
const MASK: u32 = (1 << TLB_PAGE_BITS) - 1;

/// Translation counters. These are host diagnostics and excluded from snapshots.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct JitStats {
    /// Blocks executed by either backend.
    pub blocks: u64,
    /// Blocks executed as native code.
    pub compiled: u64,
    /// Blocks translated to IR.
    pub translated: u64,
    /// Instructions retired in translated blocks.
    pub retired: u64,
    /// Steps handed to the reference interpreter.
    pub interpreted: u64,
}

#[derive(Debug)]
pub(in crate::aprofile) struct Runtime {
    disp: Dispatcher,
    sources: Vec<Source>,
    // Dispatch hints only. A collision can move the next translation
    // attempt earlier or later, never select which code will execute.
    cold: Option<Vec<u8>>,
    serial: u64,
    retired: u64,
    interpreted: u64,
    /// Where a block last stopped on an access it could not serve: the
    /// interpreter has that instruction, and asking the block again first
    /// would only be refused again. A hint, as `cold` is.
    refused: Option<u32>,
    /// What a source is stamped with when the guard passes it: a new value
    /// each run, and each time a run stores into guarded code.
    stamp: u64,
}

#[derive(Debug, Default)]
struct Source {
    pc: u32,
    pa: u32,
    thumb: bool,
    key: u64,
    words: Vec<u32>,
    ready: bool,
    /// The run whose guard this source last passed ([`Runtime::stamp`]).
    seen: u64,
}

/// How many bits the set of pages holding guarded code has.
const PAGE_BITS: usize = 1024;

/// The bit a physical page has in that set.
#[inline]
fn page_bit(pa: u32) -> (usize, u64) {
    let page = pa >> 12;
    let bit = (page ^ (page >> 10)) as usize & (PAGE_BITS - 1);
    (bit / 64, 1 << (bit % 64))
}

impl Runtime {
    pub(in crate::aprofile) fn new(engine: Engine) -> Option<Box<Self>> {
        if engine == Engine::Interp {
            return None;
        }
        let disp = Dispatcher::with_cache(BlockCache::with_capacity(SLOTS));
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        let disp = match (engine == Engine::JitHost)
            .then(|| rsemu_jit::host::Engine::with_capacity(32 << 20))
            .flatten()
        {
            Some(native) => disp.with_backend(native),
            None => disp,
        };
        let mut sources = Vec::new();
        sources.resize_with(SLOTS, Source::default);
        Some(Box::new(Self {
            disp,
            sources,
            cold: (engine == Engine::JitHost).then(|| alloc::vec![16; 65536]),
            serial: 0,
            retired: 0,
            interpreted: 0,
            refused: None,
            stamp: 0,
        }))
    }

    pub(in crate::aprofile) fn stats(&self) -> JitStats {
        let d = self.disp.stats();
        JitStats {
            blocks: d.blocks,
            compiled: d.compiled,
            translated: d.translated,
            retired: self.retired,
            interpreted: self.interpreted,
        }
    }

    /// How many blocks were entered through the backend's jump table.
    #[cfg(test)]
    pub(in crate::aprofile) fn jumped(&self) -> u64 {
        self.disp.jumped()
    }

    fn run(&mut self, exec: &mut Exec<'_>, lines: &Lines, remaining: u64) -> Option<u64> {
        let pc = exec.state.regs.r[15];
        let cpsr = exec.state.regs.cpsr;
        let thumb = cpsr & psr::T != 0;
        if exec.state.reset_pending
            || exec.state.halted
            || exec.state.flat_fetch
            || exec.cfg.endian != Endian::Little
            // A block's loads and stores are little-endian.
            || exec.data_big_endian()
            // A block is lifted for an entry outside an `IT` block.
            || exec.itstate().in_block()
            || pc & if thumb { 1 } else { 3 } != 0
            || pending(lines, cpsr)
        {
            return None;
        }
        exec.sample_regime();
        exec.tlb
            .sync(exec.regime.generation, exec.space.generation());
        self.stamp = self.stamp.wrapping_add(1);
        let mut front = Front {
            arch: exec.cfg.arch,
            space: exec.space,
            sources: &mut self.sources,
            serial: &mut self.serial,
            stamp: &mut self.stamp,
            slot: 0,
            thumb,
            pending: None,
            first: true,
        };
        if !front.admit(exec, pc) {
            return None;
        }
        let code = front.code();
        let mut host = Host::new(exec, remaining, lines, code);
        let run = self
            .disp
            .run(&mut front, &mut host, u64::from(pc), CHAIN)
            .ok()?;
        let mut at = run.pc as u32;
        if let Stop::Fault(fault) = &run.stop {
            // An access the block could not serve. The state is the boundary
            // in front of the instruction; what the instruction had been
            // charged before the access comes back off, and the interpreter
            // has it next.
            host.used -= fault.charged_ticks - fault.retired_ticks;
            at = fault.pc as u32;
            self.refused = Some(at);
        }
        // Nothing has moved: a refused first instruction, or a backend that
        // would not run the block.
        if run.blocks == 0 || host.used == 0 || matches!(run.stop, Stop::Unsupported { .. }) {
            return None;
        }
        self.retired = self.retired.wrapping_add(run.insns as u64);
        let used = host.used;
        host.publish(at);
        exec.state.cycles = exec.state.cycles.wrapping_add(used);
        Some(used)
    }
}

impl Exec<'_> {
    pub(in crate::aprofile) fn translated(&mut self, lines: &Lines, remaining: u64) -> Option<u64> {
        // A block is built without the report in it, so none runs while an
        // access watch is attached (`core::exec::observe`, "What an engine
        // has to do": decline).
        if self.observing() {
            return None;
        }
        let active = self.derived.jit.as_mut()?;
        let pc = self.state.regs.r[15];
        if active.refused.take() == Some(pc) {
            active.interpreted = active.interpreted.wrapping_add(1);
            return None;
        }
        let index = (((pc >> 1) ^ (pc >> 17)) & 0xffff) as usize;
        if let Some(cold) = &mut active.cold
            && cold[index] != 0
        {
            cold[index] -= 1;
            active.interpreted = active.interpreted.wrapping_add(1);
            return None;
        }
        let mut jit = self.derived.jit.take()?;
        let before = jit.retired;
        let used = jit.run(self, lines, remaining);
        // Compiling cold boot paths or repeatedly dispatching tiny ALU
        // fragments between interpreter-only accesses costs more than
        // stepping them. Retry periodically as the mapping and code change.
        if let Some(cold) = &mut jit.cold
            && (used.is_none() || (remaining >= 16 && jit.retired.wrapping_sub(before) < 6))
        {
            cold[index] = 255;
        }
        if used.is_none() {
            jit.interpreted = jit.interpreted.wrapping_add(1);
        }
        self.derived.jit = Some(jit);
        used
    }
}

fn pending(lines: &Lines, cpsr: u32) -> bool {
    lines.hold.load(Ordering::Acquire)
        || lines.reset.load(Ordering::Acquire)
        || lines.event.load(Ordering::Acquire)
        || (cpsr & psr::I == 0 && lines.irq.load(Ordering::Acquire))
        || (cpsr & psr::F == 0 && lines.fiq.load(Ordering::Acquire))
}

struct Front<'a> {
    arch: crate::aprofile::Arch,
    space: &'a AddressSpace,
    sources: &'a mut [Source],
    serial: &'a mut u64,
    stamp: &'a mut u64,
    slot: usize,
    thumb: bool,
    pending: Option<Translation>,
    first: bool,
}

/// The writable RAM around `pa`, as `(generation, from, to)`: a mapping whose
/// writes are stores into a [`RamStore`](rsemu_core::space::RamStore) and
/// reach nothing else.
#[cold]
fn writable_ram(space: &AddressSpace, pa: u32) -> Option<(u64, u32, u32)> {
    let generation = space.generation();
    let view = space.try_view()?;
    let entry = view.flat_view().entry(view.locate(u64::from(pa))?)?;
    let EntryKind::Single(leaf) = entry.kind() else {
        return None;
    };
    if entry.write_to().is_some()
        || !matches!(leaf.target(), FlatTarget::Ram(_))
        || !leaf.perms().contains(Perms::WRITE)
    {
        return None;
    }
    let from = u32::try_from(entry.start()).ok()?;
    // The top of a 32-bit space is left to the interpreter rather than
    // given a bound that does not fit.
    let to = u32::try_from(entry.end()).unwrap_or(u32::MAX);
    Some((generation, from, to))
}

/// The source guard: whether `span` still starts with `words`.
///
/// Asked on every dispatch, so the words are compared eight bytes at a read
/// where the region is little-endian — the same bytes, in fewer reads — and
/// one at a time otherwise and for what is left over. (Masking a last
/// eight-byte read to the words left over measured slower than reading them
/// singly.)
fn unchanged(span: &AccessSpan<'_>, words: &[u32], width: Width) -> bool {
    let bytes = width.bytes();
    let group = (8 / bytes) as usize;
    let mut at = 0u64;
    let mut rest = words;
    if span.endian() == Endian::Little {
        while rest.len() >= group {
            let (head, tail) = rest.split_at(group);
            let want = head
                .iter()
                .rev()
                .fold(0u64, |acc, &word| (acc << (8 * bytes)) | u64::from(word));
            if span.read_value(at, Width::U64) != Some(want) {
                return false;
            }
            at += 8;
            rest = tail;
        }
    }
    rest.iter()
        .enumerate()
        .all(|(i, &word)| span.read_value(at + i as u64 * bytes, width) == Some(u64::from(word)))
}

/// Where the source for an entry at `pc` is kept.
#[inline]
fn source_slot(pc: u32, thumb: bool) -> usize {
    let address = (pc >> 1) ^ (pc >> 14) ^ u32::from(thumb);
    address as usize & (SLOTS - 1)
}

impl Front<'_> {
    /// The physical bytes the admitted block was lifted from.
    fn code(&self) -> (u32, u32) {
        let s = &self.sources[self.slot];
        let width = if s.thumb { 2 } else { 4 };
        (s.pa, s.pa.wrapping_add(s.words.len() as u32 * width))
    }

    fn admit(&mut self, e: &mut Exec<'_>, pc: u32) -> bool {
        let pa = if e.regime.translating {
            let Some(pa) = e.tlb.resident(AccessKind::Fetch, Va(pc), e.privileged()) else {
                return false;
            };
            pa.0
        } else {
            pc
        };
        let Some(span) = e.derived.fetch.fetch_span(e.space, u64::from(pa)) else {
            return false;
        };
        let width = if self.thumb { Width::U16 } else { Width::U32 };
        let left = u64::from((MASK + 1) - (pc & MASK)).min(span.len());
        let limit = lift::MAX.min((left / width.bytes()) as usize);
        if limit == 0 {
            return false;
        }
        let read = |i: usize| {
            span.read_value(i as u64 * width.bytes(), width)
                .map(|x| x as u32)
        };
        self.slot = source_slot(pc, self.thumb);
        let s = &mut self.sources[self.slot];
        if s.pc == pc
            && s.pa == pa
            && s.thumb == self.thumb
            && !s.words.is_empty()
            && s.words.len() <= limit
            && unchanged(&span, &s.words, width)
        {
            s.seen = *self.stamp;
            return s.ready;
        }
        s.pc = pc;
        s.pa = pa;
        s.thumb = self.thumb;
        s.words.clear();
        s.ready = false;
        *self.serial = self.serial.wrapping_add(1);
        s.key = *self.serial;
        s.words.extend((0..limit).map_while(read));
        let Some((block, insns, used)) = lift::lift(&e.cfg.arch, pc, self.thumb, s.key, &s.words)
        else {
            s.words.truncate(1);
            return false;
        };
        s.words.truncate(used);
        s.ready = true;
        s.seen = *self.stamp;
        self.pending = Some(Translation {
            block,
            insns,
            page: u64::from(pa) & !rsemu_jit::PAGE_MASK,
        });
        true
    }
}

impl<'h, 'e> Frontend<Host<'h, 'e>> for Front<'_> {
    fn epoch(&mut self) -> Epoch {
        Epoch {
            topology: self.space.generation(),
            translation: 0,
        }
    }
    fn enter(&mut self, pc: u64, host: &mut Host<'h, 'e>) -> Result<Entry> {
        if ::core::mem::take(&mut self.first) {
            host.code = self.code();
            return Ok(Entry::Ready);
        }
        // An interworking exit chose the state; an address that state cannot
        // fetch from is the interpreter's to make what it will of.
        let thumb = host.slots[lift::T.0 as usize] != 0;
        if ::core::mem::take(&mut host.wrote_code) {
            *self.stamp = self.stamp.wrapping_add(1);
            // And no jump of this run stands: `Host::jump_key`.
            host.epoch = host.epoch.wrapping_add(1);
        }
        // A source this run's guard has passed, with no store into guarded
        // code since: the module's notes say why that is enough.
        let at = pc as u32;
        let slot = source_slot(at, thumb);
        let s = &self.sources[slot];
        if s.seen == *self.stamp
            && s.pc == at
            && s.thumb == thumb
            && s.ready
            && host.slots[lift::IT.0 as usize] == 0
            && !host.stop
            && !host.exec.regime_may_have_moved()
        {
            self.slot = slot;
            self.thumb = thumb;
            host.code = self.code();
            return Ok(Entry::Ready);
        }
        // A block that ended inside an `IT` block leaves the rest of it
        // to the interpreter: every block is lifted for an entry outside
        // one.
        if host.slots[lift::IT.0 as usize] == 0
            && !host.stop
            && pc as u32 & if thumb { 1 } else { 3 } == 0
            && !host.exec.regime_may_have_moved()
            && {
                self.thumb = thumb;
                self.admit(host.exec, pc as u32)
            }
        {
            host.code = self.code();
            host.guard(host.code.0);
            Ok(Entry::Ready)
        } else {
            Ok(Entry::Leave)
        }
    }
    fn key(&mut self) -> u64 {
        self.sources[self.slot].key
    }
    fn pc_slot(&self) -> RegSlot {
        lift::PC
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        if let Some(t) = self.pending.take() {
            return Ok(t);
        }
        // Dispatcher eviction can precede eviction of a source guard.
        let s = &self.sources[self.slot];
        let (block, insns, _) = lift::lift(&self.arch, pc as u32, s.thumb, s.key, &s.words)
            .expect("previously admitted instruction");
        Ok(Translation {
            block,
            insns,
            page: u64::from(s.pa) & !rsemu_jit::PAGE_MASK,
        })
    }
}

struct Host<'a, 'e> {
    exec: &'a mut Exec<'e>,
    slots: [u64; lift::SLOT_COUNT],
    used: u64,
    remaining: u64,
    /// What `used` may not reach for a block to go on: `remaining`, and
    /// zero once `stop` is set. A cell of its own, beside `used`, because
    /// generated code reads the two in place ([`FastMem::tick_plan`]).
    limit: u64,
    lines: &'a Lines,
    cpsr: u32,
    /// The physical bytes of the block that is running, `[from, to)`.
    code: (u32, u32),
    /// A store changed them: the run ends at the next boundary.
    stop: bool,
    /// The pages holding code this run's guard has passed ([`page_bit`]).
    guarded: [u64; PAGE_BITS / 64],
    /// A store went into one of them: no stamp of this run stands.
    wrote_code: bool,
    /// Which validation of this run's sources stands: moved, with the
    /// stamp, at the first block entry after a store into guarded code.
    /// Half of the jump key ([`Host::jump_key`]).
    epoch: u64,
    /// The topology the run began under, which is the dispatcher's
    /// [`Epoch`] for it.
    topology: u64,
    /// Physical addresses `[from, to)` known to be writable RAM and nothing
    /// else, and the topology generation that was true of.
    ram: (u64, u32, u32),
}

impl<'a, 'e> Host<'a, 'e> {
    fn new(exec: &'a mut Exec<'e>, remaining: u64, lines: &'a Lines, code: (u32, u32)) -> Self {
        let regs = &exec.state.regs;
        // `ITSTATE` starts clear: `Runtime::run` declines inside a block.
        let mut slots = [0; lift::SLOT_COUNT];
        for (slot, &r) in slots.iter_mut().zip(&regs.r) {
            *slot = u64::from(r);
        }
        for (i, slot) in slots[16..20].iter_mut().enumerate() {
            *slot = u64::from(regs.cpsr >> (31 - i) & 1);
        }
        slots[20] = u64::from(regs.cpsr & psr::Q != 0);
        slots[21] = u64::from((regs.cpsr & psr::GE) >> 16);
        slots[lift::T.0 as usize] = u64::from(regs.cpsr & psr::T != 0);
        let cpsr = regs.cpsr;
        let topology = exec.space.generation();
        let mut host = Host {
            exec,
            slots,
            used: 0,
            remaining,
            limit: remaining,
            lines,
            cpsr,
            code,
            stop: false,
            guarded: [0; PAGE_BITS / 64],
            wrote_code: false,
            epoch: 0,
            topology,
            ram: (0, 0, 0),
        };
        // A block lies within one small page of the TLB, so within one page.
        host.guard(code.0);
        host
    }

    /// Note that the page at `pa` holds code the guard has passed.
    #[inline]
    fn guard(&mut self, pa: u32) {
        let (word, bit) = page_bit(pa);
        self.guarded[word] |= bit;
    }
    fn publish(self, pc: u32) {
        let regs = &mut self.exec.state.regs;
        for (reg, &value) in regs.r[..15].iter_mut().zip(&self.slots) {
            *reg = value as u32;
        }
        regs.r[15] = pc;
        regs.cpsr &= !(psr::N | psr::Z | psr::C | psr::V | psr::Q | psr::GE);
        regs.cpsr |= ((self.slots[20] as u32 & 1) << 27) | ((self.slots[21] as u32 & 15) << 16);
        for (i, &slot) in self.slots[16..20].iter().enumerate() {
            regs.cpsr |= ((slot & 1) as u32) << (31 - i);
        }
        // What an interworking exit left; the entry's otherwise.
        if self.slots[lift::T.0 as usize] & 1 != 0 {
            regs.cpsr |= psr::T;
        } else {
            regs.cpsr &= !psr::T;
        }
        // Clear at the entry and on a part without Thumb-2, where nothing
        // writes it and the bits are not this engine's to touch.
        let it = self.slots[lift::IT.0 as usize] as u32 & 0xff;
        if it != 0 {
            regs.cpsr = (regs.cpsr & !psr::IT) | ((it >> 2) << 10) | ((it & 0b11) << 25);
        }
    }
}

impl Exec<'_> {
    /// Where an access a block makes lands, if it is one a block may make:
    /// naturally aligned and translated without a walk.
    #[inline]
    fn lifted_address(&mut self, va: u32, width: Width, kind: AccessKind) -> Option<u32> {
        // The interpreter settles the regime before every instruction; a
        // block does at its entry, so an access made after another core has
        // moved it is not one to make from here.
        if !width.is_aligned(u64::from(va)) || self.regime_may_have_moved() {
            return None;
        }
        if self.regime.translating {
            let privileged = self.privileged();
            Some(self.tlb.resident(kind, Va(va), privileged)?.0)
        } else {
            Some(va)
        }
    }

    /// A block's load: the interpreter's `load` where that is one read of
    /// plain memory, and `None` — with nothing done — where it is not.
    fn lifted_load(&mut self, va: u32, width: Width) -> Option<u32> {
        let pa = self.lifted_address(va, width, AccessKind::Read)?;
        // Plain memory, to the end of the operand: a device is the
        // interpreter's, with the cycle count where the device expects it.
        // The span's read is the space's own for memory it covers.
        let span = self.derived.mem.load_span(self.space, u64::from(pa))?;
        Some(span.read_value(0, width)? as u32)
    }

    /// A block's store: the interpreter's own, where it is one write of
    /// plain RAM. The physical address it wrote, or `None` with nothing
    /// done.
    ///
    /// `ram` is the caller's memo of where RAM is. A store is made here only
    /// into a mapping that is RAM for writes as well as reads: a ROM whose
    /// writes go to a device, or are a policy, is the interpreter's, with
    /// the cycle count where the device expects it.
    fn lifted_store(
        &mut self,
        va: u32,
        width: Width,
        value: u32,
        ram: &mut (u64, u32, u32),
    ) -> Option<u32> {
        let pa = self.lifted_address(va, width, AccessKind::Write)?;
        let generation = self.space.generation();
        let last = pa.wrapping_add(width.bytes() as u32 - 1);
        if ram.0 != generation || pa < ram.1 || last >= ram.2 || last < pa {
            *ram = writable_ram(self.space, pa)?;
            if last >= ram.2 || last < pa {
                return None;
            }
        }
        // `Exec::store_at` from the write on: the address is aligned and
        // translated, the block charges the cycle, and a block runs
        // little-endian with no watch attached.
        let attrs = self.base_attrs().with_privileged(self.privileged());
        self.derived
            .mem
            .write(self.space, u64::from(pa), width, u64::from(value), attrs)
            .ok()?;
        if let Some(global) = self.global {
            global.observe_store(self.cfg.requester, u64::from(pa), width.bytes() as u32);
        }
        Some(pa)
    }
}

impl IrHost for Host<'_, '_> {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        self.slots[slot.0 as usize].into()
    }
    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots[slot.0 as usize] = value as u64;
    }
    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        self.exec
            .lifted_load(addr as u32, mem.size)
            .map(u64::from)
            .ok_or(BusError::BadAccess)
    }
    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        let pa = self
            .exec
            .lifted_store(addr as u32, mem.size, value as u32, &mut self.ram)
            .ok_or(BusError::BadAccess)?;
        let end = pa.wrapping_add(mem.size.bytes() as u32);
        if pa < self.code.1 && end > self.code.0 {
            self.stop = true;
            // What `headroom` answers from, which generated code reads in
            // place: nothing more of this block.
            self.limit = 0;
        }
        // An aligned store lies within one page.
        let (word, bit) = page_bit(pa);
        if self.guarded[word] & bit != 0 {
            self.wrote_code = true;
            self.guarded = [0; PAGE_BITS / 64];
        }
        Ok(())
    }
    fn charge(&mut self, ticks: u64) {
        self.used += ticks;
    }
    fn call_helper(&mut self, id: u32, args: &[u128]) -> Result<(u128, u128)> {
        lift::helper(id, args).ok_or(rsemu_core::error::Error::Unimplemented(
            "A-profile media helper",
        ))
    }
    fn insn_start(&mut self, _mark: &InsnStart) {}
    fn spent(&self) -> bool {
        self.stop || self.used >= self.remaining || pending(self.lines, self.cpsr)
    }
    fn headroom(&self) -> Option<u64> {
        // `limit` is `remaining`, or zero once a store has stopped the run.
        // Exactly the two cells `tick_plan` publishes, and nothing else.
        Some(self.limit.saturating_sub(self.used))
    }
    fn stretch(&mut self, s: &Stretch<'_>) {
        // The count moving and nothing more: `tick_plan` promises it.
        self.used = self.used.wrapping_add(s.before + s.after);
    }
}
impl StoreLog for Host<'_, '_> {
    fn drain_dirty(&mut self, _sink: &mut dyn FnMut(u64)) {}
}
impl FastMem for Host<'_, '_> {
    fn slot_plan(&mut self) -> Option<SlotPlan> {
        Some(SlotPlan {
            base: self.slots.as_ptr(),
        })
    }
    fn slot_store_plan(&mut self) -> Option<SlotStorePlan> {
        Some(SlotStorePlan {
            base: self.slots.as_mut_ptr(),
            len: self.slots.len(),
        })
    }
    fn links(&self) -> bool {
        true
    }
    fn link_room(&mut self) -> u64 {
        if self.spent() {
            0
        } else {
            self.remaining.saturating_sub(self.used).min(256)
        }
    }

    /// A chain may enter a block it has entered before in this run without
    /// the step: what the stamp on a source already says of an entry — the
    /// guard passed it in this run, and no store has gone into guarded code
    /// since — said once more, in the dispatcher's terms.
    fn jumps(&self) -> bool {
        true
    }

    /// The key is the validation of the sources that stands and the
    /// instruction set the entry is in, which with the PC is everything
    /// [`Front::enter`]'s stamped path asks of a source.
    ///
    /// `None` wherever a step would not have gone straight on to the block
    /// it went to before:
    ///
    /// * a store has gone into a page holding guarded code, and the next
    ///   entry owes every source a new comparison (`wrote_code`; the entry
    ///   that pays it moves `epoch`, so what was filled before it is never
    ///   found again);
    /// * the block ended inside an `IT` block, which is the interpreter's;
    /// * the run is over: the allowance, a store into the running block, an
    ///   interrupt line, a hold or a reset (`spent`);
    /// * another core may have changed the translation regime, or the
    ///   address map is not the one the run began under.
    ///
    /// Nothing else a block is keyed on can differ between two boundaries
    /// of one run. A block changes no mode, no mask, no `CPSR.E` and no
    /// system register, makes no walk and reaches no device, so the
    /// privilege, the ASID, the tables and the TLB's contents are what they
    /// were when the run began; a table does not outlive the run.
    fn jump_key(&mut self, _pc: u64) -> Option<u64> {
        if self.wrote_code
            || self.slots[lift::IT.0 as usize] != 0
            || self.spent()
            || self.exec.regime_may_have_moved()
            || self.exec.space.generation() != self.topology
        {
            return None;
        }
        Some((self.epoch << 1) | u64::from(self.slots[lift::T.0 as usize] != 0))
    }

    /// What `Front::enter` leaves in this host for a block: the physical
    /// bytes it was lifted from, which a store is checked against. (The
    /// page they are in is guarded already: it was when the step that
    /// filled the entry was made, and the set is emptied only by a store
    /// that also retires every key.)
    fn jump_note(&mut self) -> u64 {
        u64::from(self.code.0) | (u64::from(self.code.1) << 32)
    }

    fn jump_taken(&mut self, note: u64) {
        self.code = (note as u32, (note >> 32) as u32);
    }

    /// The two cells `headroom` and `stretch` are made of.
    fn tick_plan(&mut self) -> Option<TickPlan> {
        Some(TickPlan {
            used: &raw mut self.used,
            limit: &raw const self.limit,
        })
    }
}

/// What a test arranges before asking a host for its jump key.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::aprofile) enum JumpProbe {
    /// Nothing: a boundary in the middle of a run.
    Clear,
    /// A store went into a page holding guarded code.
    WroteCode,
    /// The block ended inside an `IT` block.
    InItBlock,
    /// A store went into the running block.
    Stopped,
    /// The allowance is used up.
    Spent,
    /// Another core moved the translation regime.
    RegimeMoved,
    /// An interworking exit left Thumb state.
    Thumb,
    /// The sources have been validated again since.
    NextEpoch,
}

#[cfg(test)]
impl Exec<'_> {
    /// The jump key a host gives at a boundary under `probe`, with `between`
    /// run after the host is made: what `Host::jump_key`'s guards are held
    /// to one at a time, the ones only another thread can trip included.
    pub(in crate::aprofile) fn jump_key_probe(
        &mut self,
        lines: &Lines,
        probe: JumpProbe,
        between: &mut dyn FnMut(),
    ) -> Option<u64> {
        self.sample_regime();
        let mut host = Host::new(self, 100, lines, (0x1000, 0x1010));
        between();
        match probe {
            JumpProbe::Clear => {}
            JumpProbe::WroteCode => host.wrote_code = true,
            JumpProbe::InItBlock => host.slots[lift::IT.0 as usize] = 0b0000_0110,
            JumpProbe::Stopped => {
                // What `Host::store` does for a store into the block.
                host.stop = true;
                host.limit = 0;
            }
            JumpProbe::Spent => host.charge(100),
            JumpProbe::RegimeMoved => host.exec.sampled = None,
            JumpProbe::Thumb => host.slots[lift::T.0 as usize] = 1,
            JumpProbe::NextEpoch => host.epoch += 1,
        }
        let key = host.jump_key(0x1000);
        // The tick cells say what `headroom` says, whatever the probe did.
        let plan = host.tick_plan().expect("a tick plan");
        assert!(::core::ptr::eq(plan.used, &raw const host.used));
        assert!(::core::ptr::eq(plan.limit, &raw const host.limit));
        assert_eq!(
            host.headroom(),
            Some(host.limit.saturating_sub(host.used)),
            "{probe:?}"
        );
        assert_eq!(host.headroom() == Some(0), host.stop || host.used >= 100);
        key
    }
}
