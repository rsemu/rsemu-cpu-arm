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
//! A block serves accesses within a single resident translation (or with
//! translation off) and one plain memory span. An ordinary unaligned word or
//! halfword can also be served where the interpreter would split it, counting
//! every byte's cycle and translation hit. The native alignment check sends
//! such an access here. A data TLB miss can be resolved by a host MMU
//! without guest bus cycles. A descriptor walk, permission or alignment
//! fault, device or hole is left to the interpreter. The block stops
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
use rsemu_core::sync::{AtomicBool, AtomicU64};
use rsemu_ir::{Align, InsnStart, IrHost, MemOp, RegSlot, Stretch};
use rsemu_jit::{
    BlockCache, Dispatcher, Entry, Epoch, FastMem, Frontend, SlotPlan, SlotStorePlan, Stop,
    StoreLog, SubpagePlan, TickPlan, Translation,
};

const SLOTS: usize = 8192;
const WAYS: usize = 4;
const SETS: usize = SLOTS / WAYS;
const _: () = assert!(SETS.is_power_of_two() && SLOTS == SETS * WAYS);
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
    /// Host system call handling at first dispatch. Process loader
    /// warm-up and short retries belong to this policy only.
    process: bool,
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
    /// Whether the block makes a load or a store.
    accesses: bool,
    /// Whether the words were lifted for a run with the floating-point
    /// unit on (`Exec::lifts_float`), and whether that decided anything:
    /// whether a word of the VFP space was met. A source that met none is
    /// good for either kind of run.
    float: bool,
    vfp: bool,
}

/// What a host is told of the block it is about to run, in one word: the
/// physical bytes it was lifted from, `[from, to)` — `from` in the low
/// half, `to` in the high — and whether it makes a load or a store, in the
/// low bit of `to`, which an instruction boundary leaves clear.
///
/// One word because it is what the dispatcher keeps beside a jump and
/// hands back when one is taken, on the path where every instruction is
/// counted: taking it is one store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Code(u64);

impl Code {
    /// The bit for "makes a load or a store".
    const ACCESSES: u64 = 1 << 32;

    fn new(from: u32, bytes: u32, accesses: bool) -> Code {
        let to = from.wrapping_add(bytes);
        debug_assert!(from & 1 == 0 && to & 1 == 0 && bytes <= MASK + 1);
        Code(u64::from(from) | (u64::from(to | u32::from(accesses)) << 32))
    }

    /// The first byte.
    #[inline]
    fn from(self) -> u32 {
        self.0 as u32
    }

    /// Whether a store of `bytes` bytes at `pa` went
    /// into the block.
    #[inline]
    fn holds(self, pa: u32, bytes: u32) -> bool {
        // `pa < to`, with the flag left where it is: `to` is even, so for
        // an even `pa` the one added to each side or to neither changes
        // nothing, and an odd `pa` is below an even `to` exactly when it is
        // not above it.
        (pa | 1) < (self.0 >> 32) as u32 && pa.wrapping_add(bytes) > self.from()
    }

    /// Whether the block makes a load or a store.
    #[inline]
    fn accesses(self) -> bool {
        self.0 & Code::ACCESSES != 0
    }

    /// This block for a run that has no tables for generated code to read:
    /// its accesses are calls, as if it had none to make inline.
    #[inline]
    fn without_accesses(self) -> Code {
        Code(self.0 & !Code::ACCESSES)
    }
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

// Short-lived processes spend a disproportionate amount of time
// compiling their loader. Wait longer for the first entry to a block
// when the host is handling system calls. A loop's successors need
// only a few visits, enough to keep one-off fallthroughs out of the
// compiler. Whole machines still translate short polling loops early.
const MACHINE_WARMUP: u8 = 16;
const PROCESS_WARMUP: u8 = 128;
const CHAIN_WARMUP: u8 = 8;
const SHORT_RETRY: u8 = 32;

#[inline]
fn cold_index(pc: u32) -> usize {
    (((pc >> 1) ^ (pc >> 17)) & 0xffff) as usize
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
            .then(|| rsemu_jit::host::Engine::with_subpage_capacity(32 << 20))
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
            cold: (engine == Engine::JitHost).then(Vec::new),
            process: false,
            serial: 0,
            retired: 0,
            interpreted: 0,
            refused: None,
            stamp: 0,
        }))
    }

    /// The actual backend decides whether to keep the shadow. A host
    /// request can still fall back to IR if code allocation failed.
    pub(in crate::aprofile) fn inlined(&self) -> Option<(u64, u64)> {
        #[cfg(any(
            all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
            all(
                feature = "jit-arm64",
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        ))]
        if let Some(backend) = self.disp.backend() {
            let stats = backend.stats();
            return Some((stats.fast_loads, stats.fast_stores));
        }
        None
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
        let float = exec.lifts_float();
        self.stamp = self.stamp.wrapping_add(1);
        let mut front = Front {
            cold: self.cold.as_deref().filter(|_| self.process),
            arch: exec.cfg.arch,
            space: exec.space,
            sources: &mut self.sources,
            serial: &mut self.serial,
            stamp: &mut self.stamp,
            slot: 0,
            thumb,
            float,
            pending: None,
            first: true,
        };
        if !front.admit(exec, pc) {
            return None;
        }
        let code = front.code();
        let mut host = Host::new(exec, remaining, lines, code, float);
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
        let index = cold_index(pc);
        if let Some(cold) = &mut active.cold {
            if cold.is_empty() {
                // The host can install the exit mask after selecting the
                // engine. Sample it once, on the first dispatch attempt.
                active.process = self.exits.contains(rsemu_core::exec::ExitReason::SYSCALL);
                let warmup = if active.process {
                    PROCESS_WARMUP
                } else {
                    MACHINE_WARMUP
                };
                cold.resize(65536, warmup);
            }
            if cold[index] != 0 {
                cold[index] -= 1;
                active.interpreted = active.interpreted.wrapping_add(1);
                return None;
            }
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
            // Process mappings can warm up after a single refused
            // access. Whole machines repeatedly encounter short IRQ
            // handlers and MMIO at the same PC. Retrying those every
            // 32 visits costs more than interpreting the fragment.
            cold[index] = if jit.process && (used.is_some() || jit.refused.is_some()) {
                SHORT_RETRY
            } else {
                u8::MAX
            };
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
    cold: Option<&'a [u8]>,
    arch: crate::aprofile::Arch,
    space: &'a AddressSpace,
    sources: &'a mut [Source],
    serial: &'a mut u64,
    stamp: &'a mut u64,
    slot: usize,
    thumb: bool,
    /// Whether the run is one a block may hold VFP instructions in
    /// (`Exec::lifts_float`).
    float: bool,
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
    if entry.endian() != Endian::Little
        || entry.write_to().is_some()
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

/// How the RAM mapped around `pa` keeps its dirty log, for
/// [`Tlb::mark`](crate::aprofile::cp::Tlb::mark): the mapping's bounds, the
/// byte of the store its first address is, and the size of the log's unit.
///
/// Asked of a page generated code has stored through, which `rsemu-jit`'s
/// table holds only for RAM at a fixed place in its store — no window that
/// repeats or can be moved — so where an address lies in the log is the one
/// sum. A unit of zero bits, for which nothing is kept, if this is somehow
/// not RAM.
#[cold]
fn granules(space: &AddressSpace, pa: u32) -> Option<crate::aprofile::cp::Granules> {
    let generation = space.generation();
    let view = space.try_view()?;
    let entry = view.flat_view().entry(view.locate(u64::from(pa))?)?;
    let from = u32::try_from(entry.start()).ok()?;
    let to = u32::try_from(entry.end()).unwrap_or(u32::MAX);
    let (base, bits) = match entry.kind() {
        EntryKind::Single(leaf) => match leaf.target() {
            FlatTarget::Ram(store) => (leaf.offset_of(0), store.page_size().trailing_zeros()),
            _ => (0, 0),
        },
        _ => (0, 0),
    };
    Some(crate::aprofile::cp::Granules {
        generation,
        from,
        to,
        base,
        bits,
    })
}

/// Whether a block's own access of `kind` at `pa` is one the core makes
/// for it (`Exec::lifted_load`, `Exec::lifted_store`) over the whole of the
/// one-kibibyte page: the condition on top of `rsemu-jit`'s own under
/// which generated code is given the page (`cp::Shadow`).
///
/// A store is: into RAM mapped here, writable, with no other write target.
/// A load needs nothing more than the table asks.
pub(in crate::aprofile) fn serves(space: &AddressSpace, kind: AccessKind, pa: u32) -> bool {
    match kind {
        AccessKind::Write => {
            let page = pa & !MASK;
            writable_ram(space, page)
                .is_some_and(|(_, from, to)| from <= page && page.wrapping_add(MASK) < to)
        }
        _ => true,
    }
}

/// Whether the stored instructions still match the start of `span`.
///
/// Compare the exact source bytes. A little-endian span lets us check
/// full eight-byte groups and a remaining Thumb pair with one read each.
/// Keep instruction-sized reads for other byte orders.
fn unchanged(span: &AccessSpan<'_>, words: &[u32], width: Width) -> bool {
    if span.endian() != Endian::Little {
        return words.iter().enumerate().all(|(i, &word)| {
            span.read_value(i as u64 * width.bytes(), width) == Some(u64::from(word))
        });
    }

    let mut at = 0;
    if width == Width::U16 {
        let (groups, mut rest) = words.as_chunks::<4>();
        for &[a, b, c, d] in groups {
            let want = u64::from(a | b << 16) | (u64::from(c | d << 16) << 32);
            if span.read_value(at, Width::U64) != Some(want) {
                return false;
            }
            at += 8;
        }
        if let Some((&[a, b], tail)) = rest.split_first_chunk() {
            if span.read_value(at, Width::U32) != Some(u64::from(a | b << 16)) {
                return false;
            }
            at += 4;
            rest = tail;
        }
        rest.first()
            .is_none_or(|&last| span.read_value(at, Width::U16) == Some(u64::from(last)))
    } else {
        let (groups, rest) = words.as_chunks::<2>();
        for &[a, b] in groups {
            let want = u64::from(a) | (u64::from(b) << 32);
            if span.read_value(at, Width::U64) != Some(want) {
                return false;
            }
            at += 8;
        }
        rest.first()
            .is_none_or(|&last| span.read_value(at, Width::U32) == Some(u64::from(last)))
    }
}

/// First slot of a set. Keep the last admission here so the stamped
/// fast path in `enter` still probes a single source.
#[inline]
fn source_slot(pc: u32, thumb: bool) -> usize {
    let address = (pc >> 1) ^ (pc >> 14) ^ u32::from(thumb);
    let set = (address ^ (address >> SETS.ilog2())) as usize & (SETS - 1);
    set * WAYS
}

impl Front<'_> {
    /// The physical bytes the admitted block was lifted from, and whether
    /// it makes a load or a store.
    fn code(&self) -> Code {
        let s = &self.sources[self.slot];
        let width = if s.thumb { 2 } else { 4 };
        Code::new(s.pa, s.words.len() as u32 * width, s.accesses)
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
        // A direct-mapped collision used to give each visit a new
        // key, repeatedly lifting and compiling both sides of a call.
        // Promote a matching source or reuse the least recently
        // admitted slot. A key moves with its words. The address,
        // mapping, floating-point regime and bytes are still checked
        // below before any translation can be reused.
        let set = &mut self.sources[self.slot..self.slot + WAYS];
        if set[0].pc != pc || set[0].thumb != self.thumb {
            let last = set
                .iter()
                .position(|s| s.pc == pc && s.thumb == self.thumb)
                .unwrap_or(WAYS - 1);
            set[..=last].rotate_right(1);
        }
        let s = &mut set[0];
        if s.pc == pc
            && s.pa == pa
            && s.thumb == self.thumb
            && (!s.vfp || s.float == self.float)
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
        s.float = self.float;
        let (lifted, vfp) = lift::lift(&e.cfg.arch, pc, self.thumb, s.float, s.key, &s.words);
        s.vfp = vfp;
        let Some((block, insns, used)) = lifted else {
            s.words.truncate(1);
            return false;
        };
        s.words.truncate(used);
        s.accesses = block.insts().iter().any(|inst| inst.mem.is_some());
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
            host.enter(self.code());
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
        // An address map that is not the one the run began under: what the
        // host has published of memory (`Host::plans`) was true of the old
        // one, so the run ends and the next begins from the new.
        if host.exec.space.generation() != host.topology {
            return Ok(Entry::Leave);
        }
        let at = pc as u32;
        let slot = source_slot(at, thumb);
        let s = &self.sources[slot];
        if s.seen == *self.stamp
            && s.pc == at
            && s.thumb == thumb
            && s.ready
            && host.slots[lift::IT.0 as usize] == 0
            && !host.stop
            && !host.regime_moved()
        {
            self.slot = slot;
            self.thumb = thumb;
            host.enter(self.code());
            return Ok(Entry::Ready);
        }
        // Let the interpreter take the first few visits to a cold
        // successor. A previously compiled source can skip this delay
        // but must still pass the ordinary guards below.
        if let Some(cold) = self.cold
            && cold[cold_index(at)] > PROCESS_WARMUP - CHAIN_WARMUP
            && !(s.pc == at && s.thumb == thumb && s.ready)
        {
            return Ok(Entry::Leave);
        }
        // A block that ended inside an `IT` block leaves the rest of it
        // to the interpreter: every block is lifted for an entry outside
        // one.
        if host.slots[lift::IT.0 as usize] == 0
            && !host.stop
            && pc as u32 & if thumb { 1 } else { 3 } == 0
            && !host.regime_moved()
            && {
                self.thumb = thumb;
                self.admit(host.exec, pc as u32)
            }
        {
            host.enter(self.code());
            host.guard(host.code.from());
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
        let (block, insns, _) =
            lift::lift(&self.arch, pc as u32, s.thumb, s.float, s.key, &s.words)
                .0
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
    /// What `used` may not reach for a block to go on: the run's
    /// allowance, and zero once `stop` is set. A cell of its own, beside `used`, because
    /// generated code reads the two in place ([`FastMem::tick_plan`]).
    limit: u64,
    lines: &'a Lines,
    /// The IRQ and FIQ lines as this run sees them: the line itself where
    /// `CPSR` leaves it unmasked — no block changes a mask — and a line
    /// that is never raised where it does not. So that a block boundary
    /// asks five lines one way, with no test of the masks between them.
    irq: &'a AtomicBool,
    fiq: &'a AtomicBool,
    /// The block that is running: its bytes, which a store is checked
    /// against, and — in a run with tables for generated code to read
    /// (`plans`) — whether it has an access to make through them. A block
    /// without one is spared the tables.
    code: Code,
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
    /// No other CPU is registered for this run. Both direct accesses
    /// and combining the bytes of an unaligned access require this.
    solo: bool,
    /// Where generated code may make a block's loads and stores itself
    /// ([`Host::plan`]), decided once for the run.
    plans: (SubpagePlan, SubpagePlan),
    /// The stamp that moves when another core changes the translation
    /// regime, and what it stood at when the run sampled the regime:
    /// `Exec::regime_may_have_moved`, kept where a block boundary asks it
    /// with one load.
    regime: (&'a AtomicU64, u64),
    /// Physical addresses `[from, to)` known to be writable RAM and nothing
    /// else, and the topology generation that was true of.
    ram: (u64, u32, u32),
    /// Whether the floating-point registers are in `slots`, to be written
    /// back with the rest (`Exec::lifts_float`).
    float: bool,
}

impl<'a, 'e> Host<'a, 'e> {
    // Built where the run keeps it: out of line it was built and then
    // moved, and the slots are most of it.
    #[inline]
    fn new(
        exec: &'a mut Exec<'e>,
        remaining: u64,
        lines: &'a Lines,
        code: Code,
        float: bool,
    ) -> Self {
        let regs = &exec.state.regs;
        // Never raised: what a masked line is to this run.
        static QUIET: AtomicBool = AtomicBool::new(false);
        let irq = if regs.cpsr & psr::I == 0 {
            &lines.irq
        } else {
            &QUIET
        };
        let fiq = if regs.cpsr & psr::F == 0 {
            &lines.fiq
        } else {
            &QUIET
        };
        let topology = exec.space.generation();
        // An MMU that makes no promise about its regime, or a regime not
        // sampled: a stamp that never stands where it was seen.
        static UNSTAMPED: AtomicU64 = AtomicU64::new(0);
        let regime = match (exec.stamp, exec.sampled) {
            (Some(stamp), Some(seen)) => (stamp, seen),
            _ => (&UNSTAMPED, 1),
        };
        let mut host = Host {
            solo: crate::solo_cpu(exec.space, exec.slot),
            exec,
            slots: [0; lift::SLOT_COUNT],
            used: 0,
            limit: remaining,
            lines,
            irq,
            fiq,
            code,
            stop: false,
            guarded: [0; PAGE_BITS / 64],
            wrote_code: false,
            epoch: 0,
            topology,
            plans: (SubpagePlan::EMPTY, SubpagePlan::EMPTY),
            regime,
            ram: (0, 0, 0),
            float,
        };
        // Filled where they are, not built and moved: the array is most of
        // the host. `ITSTATE` starts clear: `Runtime::run` declines inside
        // a block.
        let regs = &host.exec.state.regs;
        for (slot, &r) in host.slots.iter_mut().zip(&regs.r) {
            *slot = u64::from(r);
        }
        // The floating-point registers, for a run whose blocks may read
        // them; no block of any other run does.
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if float {
            let vfp = &host.exec.state.vfp;
            host.slots[lift::D0 as usize..][..vfp.d.len()].copy_from_slice(&vfp.d);
            host.slots[lift::FPSCR.0 as usize] = u64::from(vfp.fpscr);
        }
        for (i, slot) in host.slots[16..20].iter_mut().enumerate() {
            *slot = u64::from(regs.cpsr >> (31 - i) & 1);
        }
        host.slots[20] = u64::from(regs.cpsr & psr::Q != 0);
        host.slots[21] = u64::from((regs.cpsr & psr::GE) >> 16);
        host.slots[lift::T.0 as usize] = u64::from(regs.cpsr & psr::T != 0);
        if let Some(plans) = host.plan() {
            host.plans = plans;
        }
        host.enter(code);
        // A block lies within one small page of the TLB, so within one page.
        host.guard(code.from());
        host
    }

    /// [`Exec::regime_may_have_moved`], of the regime the run began under.
    #[inline]
    fn regime_moved(&self) -> bool {
        self.regime.0.load(Ordering::Acquire) != self.regime.1
    }

    /// `code` is the block about to run.
    #[inline]
    fn enter(&mut self, code: Code) {
        self.code = if !self.plans.0.is_empty() {
            code
        } else {
            code.without_accesses()
        };
    }

    /// The tables generated code may serve this run's loads and stores
    /// from, with no call here: the TLB's shadow for the MMU's state
    /// (`cp::Shadow`), tagged with the privilege the run is at.
    ///
    /// Asked once a run, because nothing it depends on can change inside
    /// one that goes on. A block changes no mode and no system register and
    /// makes no walk, so the privilege, whether addresses are translated
    /// and the TLB's epoch are the run's. The address map is the one the
    /// run began under at every block entry (`Front::enter`,
    /// [`Host::jump_key`]). And a run under `CPSR.E`, or with an access
    /// watch attached, is never begun.
    ///
    /// None while the space's exclusive monitor is shared: a second core
    /// on the space makes every RAM store one that takes the monitor's
    /// guard, which a write through a host address does not, and makes the
    /// regime one that another core can move under a block. Recheck the
    /// registrations on each run so a departing or returning peer takes
    /// effect without changing the guest's translations.
    ///
    /// None under an MMU that keeps no stamp ([`Mmu::regime_stamp`]): what
    /// it would say of its regime at the next instruction is not known.
    ///
    /// [`Mmu::regime_stamp`]: crate::aprofile::cp::Mmu::regime_stamp
    fn plan(&mut self) -> Option<(SubpagePlan, SubpagePlan)> {
        // The regime the run sampled has to be one that is known to stand:
        // the core makes no access of a block's under an MMU that keeps no
        // stamp (`Exec::lifted_address`), and generated code is given
        // nothing the core would not do itself.
        if !self.solo || self.regime_moved() {
            return None;
        }
        let exec = &mut *self.exec;
        let ctx = exec.shadow_context();
        if !exec.tlb.shadow_holds(ctx.translating) {
            return None;
        }
        let shadow = exec.tlb.shadow(ctx.translating, self.topology)?;
        Some(shadow.subpage_plans(ctx))
    }

    /// What a store of `bytes` bytes at physical `pa` owes this run once
    /// the bytes are in RAM, whichever way they got there.
    #[inline]
    fn stored(&mut self, pa: u32, bytes: u32) {
        // Every admitted store lies within one page. The page of the block
        // that is running is always in the set — it was put there when the
        // block was admitted, and is put back below — so one test of the
        // set answers for the block as well, and nearly every store stops
        // here.
        let (word, bit) = page_bit(pa);
        if self.guarded[word] & bit == 0 {
            return;
        }
        self.stored_to_code(pa, bytes);
    }

    /// The rest of [`Host::stored`], for a store into a page code has been
    /// run from: rare, and kept out of the path of the others.
    #[cold]
    #[inline(never)]
    fn stored_to_code(&mut self, pa: u32, bytes: u32) {
        self.wrote_code = true;
        self.guarded = [0; PAGE_BITS / 64];
        self.guard(self.code.from());
        if self.code.holds(pa, bytes) {
            self.stop = true;
            // What `headroom` answers from, which generated code reads in
            // place: nothing more of this block.
            self.limit = 0;
        }
    }

    /// Note that the page at `pa` holds code the guard has passed.
    #[inline]
    fn guard(&mut self, pa: u32) {
        let (word, bit) = page_bit(pa);
        self.guarded[word] |= bit;
    }
    // By reference: by value the host, slots and all, is moved here.
    fn publish(&mut self, pc: u32) {
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        if self.float {
            let vfp = &mut self.exec.state.vfp;
            let count = vfp.d.len();
            vfp.d
                .copy_from_slice(&self.slots[lift::D0 as usize..][..count]);
            vfp.fpscr = self.slots[lift::FPSCR.0 as usize] as u32;
        }
        #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
        let _ = self.float;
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
    /// Whether a run that begins here may hold VFP instructions in its
    /// blocks: whether the checks every one of them makes of the unit
    /// before anything else (`Exec::vfp_permitted`) pass, and go on passing
    /// until something a block does not do — a write of `CPACR`, `FPEXC`
    /// or `FPSCR`, a change of privilege — is done by the interpreter.
    ///
    /// Both coprocessors granted at this privilege, the unit enabled, and
    /// `FPSCR.Len` and `Stride` zero. Asked after the regime is sampled,
    /// which is where `CPACR` is read from.
    #[inline]
    fn lifts_float(&self) -> bool {
        #[cfg(feature = "cpu-arm-aprofile-vfp")]
        {
            use crate::aprofile::vfp::fpscr;
            let privileged = self.privileged();
            // The cache key has one enable bit for the shared D register
            // file. Only grant it if both scalar and vector access are
            // allowed on a part with Advanced SIMD.
            #[cfg(feature = "cpu-arm-aprofile-neon")]
            if self.cfg.arch.ext.neon && !super::neon::permitted(self.regime.cp_access, privileged)
            {
                return false;
            }
            let granted = |cp: u32| match (self.regime.cp_access >> (cp * 2)) & 3 {
                0b11 => true,
                0b01 => privileged,
                _ => false,
            };
            let vfp = &self.state.vfp;
            self.cfg.arch.ext.vfp.is_some()
                && granted(10)
                && granted(11)
                && vfp.enabled()
                && vfp.fpscr & (fpscr::LEN | fpscr::STRIDE) == 0
        }
        #[cfg(not(feature = "cpu-arm-aprofile-vfp"))]
        false
    }

    /// Where an access a block makes lands, without a walk.
    #[inline]
    fn lifted_address(&mut self, va: u32, kind: AccessKind) -> Option<u32> {
        // The interpreter settles the regime before every instruction; a
        // block does at its entry, so an access made after another core has
        // moved it is not one to make from here.
        if self.regime_may_have_moved() {
            return None;
        }
        if self.regime.translating {
            let privileged = self.privileged();
            let va = Va(va);
            if let Some(pa) = self.tlb.resident(kind, va, privileged) {
                return Some(pa.0);
            }
            // The interpreter will count a declined miss on replay. A
            // successful resolution replaces exactly the same TLB slot
            // and shadow entry as a walk. No access watch is active.
            let pa = self.mmu.translate_direct(va, kind, privileged)?;
            if self.regime_may_have_moved() {
                return None;
            }
            self.tlb.count_miss();
            self.cache_translation(va, kind, privileged, pa);
            Some(pa.0)
        } else {
            // Translation off: an access that comes here is one generated
            // code did not make, so its page is offered to the tables that
            // code reads, once (`cp::Shadow`). On this arm only, which a
            // translated access never takes.
            if self.tlb.has_shadow() {
                self.shadow_flat(kind, va);
            }
            Some(va)
        }
    }

    /// A block's load: the interpreter's `load` where that is one read of
    /// plain memory, and `None` — with nothing done — where it is not.
    fn lifted_load(&mut self, va: u32, width: Width) -> Option<u32> {
        let pa = self.lifted_address(va, AccessKind::Read)?;
        // Plain memory, to the end of the operand: a device is the
        // interpreter's, with the cycle count where the device expects it.
        // The span's read is the space's own for memory it covers.
        let span = self.derived.mem.load_span(self.space, u64::from(pa))?;
        // A translated VLD1 can read several lanes with a word. A
        // big-endian mapping would put them in reverse order. As with
        // direct accesses generated by the backend, leave it to the
        // interpreter (and likewise for stores in writable_ram).
        if span.endian() != Endian::Little {
            return None;
        }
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
        let pa = self.lifted_address(va, AccessKind::Write)?;
        let generation = self.space.generation();
        let last = pa.wrapping_add(width.bytes() as u32 - 1);
        if ram.0 != generation || pa < ram.1 || last >= ram.2 || last < pa {
            *ram = writable_ram(self.space, pa)?;
            if last >= ram.2 || last < pa {
                return None;
            }
        }
        // `Exec::store_at` from the write on: the address is checked and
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

    /// The world a block's accesses are made in, as the shadow tags them.
    #[inline]
    fn shadow_context(&self) -> rsemu_jit::Context {
        rsemu_jit::Context {
            level: u8::from(self.privileged()),
            translating: self.regime.translating,
        }
    }

    /// With translation off, offer the page at `pa`, where a block is
    /// about to make an access here, to the tables generated code reads:
    /// entered if the whole page is plain RAM, and remembered as not
    /// otherwise, so that the address map is asked once a page. (With
    /// translation on the question is asked where a walk is made.)
    ///
    /// Out of line, so that the path of a translated access, which never
    /// comes here, is as short as it was.
    #[inline(never)]
    fn shadow_flat(&mut self, kind: AccessKind, pa: u32) {
        let ctx = self.shadow_context();
        let space = self.space;
        self.tlb
            .shadow_fill(kind, Va(pa), super::Pa(pa), ctx, space.generation(), || {
                serves(space, kind, pa)
            });
    }

    /// What a store generated code made itself still owes, apart from what
    /// the run keeps (`Host::stored`): everything `lifted_store` and the
    /// space's own write do around the bytes. The RAM's dirty bitmap, the
    /// space's exclusive monitor, the machine's global monitor, and the
    /// TLB hit the interpreter would have counted. The physical address
    /// the store landed on.
    ///
    /// Nearly every store lands beside the one before it, in a stretch
    /// whose bit in the dirty bitmap that one set (`cp::Marked`): for those
    /// the bitmap is not looked at again, and the address comes from the
    /// note. `topology` is the address map the run began under.
    ///
    /// (The monitors are told here, inline. Telling them from a function of
    /// their own, last, so that a store with nothing else to do kept no
    /// register, measured seven host instructions a store *more*: the
    /// monitor's own slow path wants a frame wherever it is put.)
    #[inline]
    fn fast_stored(&mut self, va: u32, bytes: u32, topology: u64) -> Option<u32> {
        if self.regime.translating {
            self.tlb.count_hit();
        }
        let pa = match self.tlb.marked(va, bytes) {
            Some(pa) => pa,
            None => self.fast_marked(va, bytes, topology)?,
        };
        self.space
            .monitor()
            .note_store(u64::from(pa), u64::from(bytes));
        if let Some(global) = self.global {
            global.observe_store(self.cfg.requester, u64::from(pa), bytes);
        }
        Some(pa)
    }

    /// The first store of generated code's into a stretch: its bit in the
    /// RAM's dirty bitmap, through the shadow entry it used, and the note
    /// that spares the ones after it the same.
    #[inline(never)]
    fn fast_marked(&mut self, va: u32, bytes: u32, topology: u64) -> Option<u32> {
        let pa = self
            .tlb
            .shadow_in_use(self.regime.translating)?
            .note_fast_store(u64::from(va), u64::from(bytes))? as u32;
        let space = self.space;
        // Under the address map the entry was filled from, and so the one
        // the layout of its RAM is known for: once another thread has
        // moved the map, a store marks its own bit and nothing is kept.
        if space.generation() == topology {
            self.tlb.mark(va, pa, topology, |pa| granules(space, pa));
        }
        Some(pa)
    }
}

impl Host<'_, '_> {
    /// A3.2.1 of DDI 0406C. The first byte supplies a translation for
    /// the others only inside one 1 KiB page. Leave crossings (including
    /// address wrap) to the interpreter for the exact fault address and
    /// partial stores. The memory helpers also check the entire physical
    /// span before access. Shared memory requires individual byte accesses.
    /// A solo core's external monitor observes stores but never ordinary
    /// loads. Keep the byte notifications in order for stores.
    #[inline]
    fn split_cycles(&self, mem: &MemOp, va: u32) -> MemResult<u64> {
        if mem.size.is_aligned(u64::from(va)) {
            return Ok(0);
        }
        let extra = mem.size.bytes() - 1;
        if mem.align != Align::None
            || self.exec.regime.alignment_faults
            || !self.exec.unaligned_mode()
            || (va & MASK) + extra as u32 > MASK
            || !self.solo
            || (mem.kind == rsemu_ir::AccessKind::Store && self.exec.global.is_some())
        {
            return Err(BusError::BadAccess);
        }
        Ok(extra)
    }

    /// The block already charges one data cycle. Charge the remaining
    /// bytes only on success, before the next instruction boundary.
    #[inline]
    fn charge_split(&mut self, extra: u64) {
        if extra != 0 {
            self.used += extra;
            if self.exec.regime.translating {
                for _ in 0..extra {
                    self.exec.tlb.count_hit();
                }
            }
        }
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
        let va = addr as u32;
        let extra = self.split_cycles(mem, va)?;
        let value = self
            .exec
            .lifted_load(va, mem.size)
            .ok_or(BusError::BadAccess)?;
        self.charge_split(extra);
        Ok(u64::from(value))
    }
    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        let va = addr as u32;
        let extra = self.split_cycles(mem, va)?;
        let pa = self
            .exec
            .lifted_store(va, mem.size, value as u32, &mut self.ram)
            .ok_or(BusError::BadAccess)?;
        self.charge_split(extra);
        self.stored(pa, mem.size.bytes() as u32);
        Ok(())
    }
    fn charge(&mut self, ticks: u64) {
        self.used += ticks;
    }
    fn call_helper(&mut self, id: u32, args: &[u128]) -> Result<(u128, u128)> {
        // The error is built only where there is one: built ahead and
        // dropped, it was on the path of every helper that answers.
        let Some(value) = lift::helper(id, args) else {
            return Err(rsemu_core::error::Error::Unimplemented(
                "A-profile media helper",
            ));
        };
        Ok(value)
    }
    fn insn_start(&mut self, _mark: &InsnStart) {}
    fn spent(&self) -> bool {
        // `limit` is the allowance, and zero once `stop` is set: one
        // comparison for the two.
        //
        // And `pending`, with the masks applied when the run began and no
        // branch between the lines: each is one load, and nearly always
        // all five are clear.
        let lines = self.lines.hold.load(Ordering::Acquire)
            | self.lines.reset.load(Ordering::Acquire)
            | self.lines.event.load(Ordering::Acquire)
            | self.irq.load(Ordering::Acquire)
            | self.fiq.load(Ordering::Acquire);
        self.used >= self.limit || lines
    }
    fn headroom(&self) -> Option<u64> {
        // `limit` is the allowance, or zero once a store has stopped the run.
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
    /// The run's tables for a block that has an access to make, and none
    /// for one that has not: asked at every block entry, where a block with
    /// nothing to read through them should pay nothing for them.
    #[inline]
    fn subpage_plans(&mut self) -> (Option<SubpagePlan>, Option<SubpagePlan>) {
        if self.code.accesses() {
            (Some(self.plans.0), Some(self.plans.1))
        } else {
            (None, None)
        }
    }
    /// A load generated code made: the block charges its cycle, as it does
    /// for one made here, so what is left is the TLB hit the interpreter
    /// counts. (`defers_loads` is not answered: it would have the back end
    /// charge a tick a load of this core's does not cost.)
    #[inline]
    fn note_fast_load(&mut self) {
        if self.exec.regime.translating {
            self.exec.tlb.count_hit();
        }
    }
    /// A store generated code made: all of `IrHost::store` but the bytes.
    fn note_fast_store(&mut self, addr: u64, bytes: u64) {
        let Some(pa) = self
            .exec
            .fast_stored(addr as u32, bytes as u32, self.topology)
        else {
            debug_assert!(false, "an inlined store used an entry that holds no RAM");
            return;
        };
        self.stored(pa, bytes as u32);
    }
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
            self.limit.saturating_sub(self.used).min(256)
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
    /// system register, makes no guest page walk and reaches no device.
    /// A host MMU may fill a data translation directly. The separate
    /// instruction TLB and the regime used by these jumps stay unchanged.
    fn jump_key(&mut self, _pc: u64) -> Option<u64> {
        if self.wrote_code
            || self.slots[lift::IT.0 as usize] != 0
            || self.spent()
            || self.regime_moved()
            || self.exec.space.generation() != self.topology
        {
            return None;
        }
        Some((self.epoch << 1) | u64::from(self.slots[lift::T.0 as usize] != 0))
    }

    /// What `Front::enter` leaves in this host for a block: the physical
    /// bytes it was lifted from, which a store is checked against, and
    /// whether it has an access to make. (The
    /// page they are in is guarded already: it was when the step that
    /// filled the entry was made, and the set is emptied only by a store
    /// that also retires every key.)
    fn jump_note(&mut self) -> u64 {
        self.code.0
    }

    /// One store: the word is what `Host::enter` left at the step the note
    /// was taken at, in this run, so it says what that entry would say.
    #[inline]
    fn jump_taken(&mut self, note: u64) {
        self.code = Code(note);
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
#[cfg(all(test, feature = "std"))]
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

#[cfg(all(test, feature = "std"))]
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
        let code = Code::new(0x1000, 0x10, false);
        for code in [code, Code::new(0x1000, 0x10, true)] {
            assert_eq!(code.from(), 0x1000);
            // Every store around the block's two ends, at every width.
            for bytes in [1u32, 2, 4] {
                for pa in (0xff0u32..0x1020).filter(|pa| pa % bytes == 0) {
                    let inside = pa < 0x1010 && pa + bytes > 0x1000;
                    assert_eq!(code.holds(pa, bytes), inside, "{pa:#x}+{bytes}");
                }
            }
            assert!(!code.without_accesses().accesses());
            assert_eq!(code.without_accesses().from(), 0x1000);
        }
        assert!(Code::new(0x1000, 0x10, true).accesses() && !code.accesses());
        let mut host = Host::new(self, 100, lines, code, false);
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
            JumpProbe::RegimeMoved => host.regime.1 = host.regime.1.wrapping_add(1),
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

#[test]
fn source_guard_checks_each_byte_up_to_the_end_of_the_span() {
    use alloc::sync::Arc;
    use rsemu_core::space::{AccessCache, RamStore, Region};

    for endian in [Endian::Little, Endian::Big] {
        let space = AddressSpace::new("code", 32);
        let ram = Arc::new(RamStore::new(4096));
        let bytes = core::array::from_fn::<_, 64, _>(|i| (i as u8).wrapping_mul(97));
        ram.write_at(4096 - 64, &bytes).unwrap();
        let region = Region::ram("code", Arc::clone(&ram)).with_endian(endian);
        space.topology().map(region, 0).unwrap();

        for width in [Width::U16, Width::U32] {
            // Include misaligned eight-byte reads, each possible tail and
            // an inaccessible byte immediately after the block.
            for n in 1..=12 {
                let size = n * width.bytes();
                let start = 4096 - size;
                let mut fetch = AccessCache::new();
                let span = fetch.fetch_span(&space, start).unwrap();
                let mut words: Vec<_> = (0..n)
                    .map(|i| span.read_value(i * width.bytes(), width).unwrap() as u32)
                    .collect();
                assert!(unchanged(&span, &words, width));
                for i in 0..size {
                    let byte = bytes[(64 - size + i) as usize];
                    ram.write_at(start + i, &[byte ^ 0x80]).unwrap();
                    assert!(
                        !unchanged(&span, &words, width),
                        "{endian:?} {width:?} {n} {i}"
                    );
                    ram.write_at(start + i, &[byte]).unwrap();
                }
                words.push(0);
                assert!(!unchanged(&span, &words, width));
            }
        }
    }
}
