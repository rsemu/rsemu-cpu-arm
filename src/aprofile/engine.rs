//! The A-profile dispatcher. Only a plain executable span and a translation
//! already resident in the instruction TLB can supply a block. A walk, fault,
//! device fetch or transition through flat_fetch gets its exact interpreter
//! step. Blocks never span more than one 1 KiB TLB entry.
//!
//! These operations neither access data memory nor change execution state or
//! the interrupt masks. Thus the only observable work between their boundaries
//! is charging cycles. Anything else returns to the interpreter at its own PC.
//! A source guard checks the exact instructions on every dispatch, including
//! entries chained from other blocks. Rewrites via aliases, DMA, debugger or
//! snapshot load all get a fresh translation key. Direct self-links are local
//! to a register-only run, which cannot run another bus master.

use super::{AccessKind, Endian, Exec, Ordering, Va, Width, psr};
use crate::aprofile::{Engine, Lines, Regs, cp::TLB_PAGE_BITS, lift};
use alloc::boxed::Box;
use alloc::vec::Vec;
use rsemu_core::error::{BusError, Result};
use rsemu_core::space::MemResult;
use rsemu_ir::{InsnStart, IrHost, MemOp, RegSlot, Stretch};
use rsemu_jit::{
    BlockCache, Dispatcher, Entry, Epoch, FastMem, Frontend, SlotPlan, SlotStorePlan, Stop,
    StoreLog, Translation,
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
}

#[derive(Debug, Default)]
struct Source {
    pc: u32,
    pa: u32,
    thumb: bool,
    key: u64,
    words: Vec<u32>,
    ready: bool,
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

    fn run(&mut self, exec: &mut Exec<'_>, lines: &Lines, remaining: u64) -> Option<u64> {
        let pc = exec.state.regs.r[15];
        let cpsr = exec.state.regs.cpsr;
        let thumb = cpsr & psr::T != 0;
        if exec.state.reset_pending
            || exec.state.halted
            || exec.state.flat_fetch
            || exec.cfg.endian != Endian::Little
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
        let mut front = Front {
            exec,
            sources: &mut self.sources,
            serial: &mut self.serial,
            slot: 0,
            thumb,
            pending: None,
            first: true,
        };
        if !front.admit(pc) {
            return None;
        }
        let mut host = Host::new(&front.exec.state.regs, remaining, lines);
        let run = self
            .disp
            .run(&mut front, &mut host, u64::from(pc), CHAIN)
            .ok()?;
        // The host owns only scratch copies. Even a backend refusal leaves
        // the architectural state untouched and safe to interpret.
        if run.blocks == 0
            || host.used == 0
            || matches!(run.stop, Stop::Fault(_) | Stop::Unsupported { .. })
        {
            return None;
        }
        self.retired = self.retired.wrapping_add(run.insns as u64);
        host.publish(&mut exec.state.regs, run.pc as u32);
        exec.state.cycles = exec.state.cycles.wrapping_add(host.used);
        Some(host.used)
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

struct Front<'a, 'e> {
    exec: &'a mut Exec<'e>,
    sources: &'a mut [Source],
    serial: &'a mut u64,
    slot: usize,
    thumb: bool,
    pending: Option<Translation>,
    first: bool,
}

impl Front<'_, '_> {
    fn admit(&mut self, pc: u32) -> bool {
        let e = &mut self.exec;
        let pa = if e.regime.translating {
            let Some(pa) = e.tlb.lookup(AccessKind::Fetch, Va(pc), e.privileged()) else {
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
        let address = (pc >> 1) ^ (pc >> 14) ^ u32::from(self.thumb);
        self.slot = address as usize & (SLOTS - 1);
        let s = &mut self.sources[self.slot];
        if s.pc == pc
            && s.pa == pa
            && s.thumb == self.thumb
            && !s.words.is_empty()
            && s.words.len() <= limit
            && s.words
                .iter()
                .enumerate()
                .all(|(i, &word)| read(i) == Some(word))
        {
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
        self.pending = Some(Translation {
            block,
            insns,
            page: u64::from(pa) & !rsemu_jit::PAGE_MASK,
        });
        true
    }
}

impl Frontend<Host<'_>> for Front<'_, '_> {
    fn epoch(&mut self) -> Epoch {
        Epoch {
            topology: self.exec.space.generation(),
            translation: 0,
        }
    }
    fn enter(&mut self, pc: u64, host: &mut Host<'_>) -> Result<Entry> {
        if ::core::mem::take(&mut self.first)
            // A block that ended inside an `IT` block leaves the rest of it
            // to the interpreter: every block is lifted for an entry outside
            // one.
            || (host.slots[lift::IT.0 as usize] == 0
                && !self.exec.regime_may_have_moved()
                && self.admit(pc as u32))
        {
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
            lift::lift(&self.exec.cfg.arch, pc as u32, self.thumb, s.key, &s.words)
                .expect("previously admitted instruction");
        Ok(Translation {
            block,
            insns,
            page: u64::from(s.pa) & !rsemu_jit::PAGE_MASK,
        })
    }
}

struct Host<'a> {
    slots: [u64; lift::SLOT_COUNT],
    used: u64,
    remaining: u64,
    lines: &'a Lines,
    cpsr: u32,
}

impl<'a> Host<'a> {
    fn new(regs: &Regs, remaining: u64, lines: &'a Lines) -> Self {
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
        Host {
            slots,
            used: 0,
            remaining,
            lines,
            cpsr: regs.cpsr,
        }
    }
    fn publish(&self, regs: &mut Regs, pc: u32) {
        for (reg, &value) in regs.r[..15].iter_mut().zip(&self.slots) {
            *reg = value as u32;
        }
        regs.r[15] = pc;
        regs.cpsr &= !(psr::N | psr::Z | psr::C | psr::V | psr::Q | psr::GE);
        regs.cpsr |= ((self.slots[20] as u32 & 1) << 27) | ((self.slots[21] as u32 & 15) << 16);
        for (i, &slot) in self.slots[16..20].iter().enumerate() {
            regs.cpsr |= ((slot & 1) as u32) << (31 - i);
        } // Clear at the entry and on a part without Thumb-2, where nothing
        // writes it and the bits are not this engine's to touch.
        let it = self.slots[lift::IT.0 as usize] as u32 & 0xff;
        if it != 0 {
            regs.cpsr = (regs.cpsr & !psr::IT) | ((it >> 2) << 10) | ((it & 0b11) << 25);
        }
    }
}

impl IrHost for Host<'_> {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        self.slots[slot.0 as usize].into()
    }
    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots[slot.0 as usize] = value as u64;
    }
    fn load(&mut self, _mem: &MemOp, _addr: u64) -> MemResult<u64> {
        Err(BusError::BadAccess)
    }
    fn store(&mut self, _mem: &MemOp, _addr: u64, _value: u64) -> MemResult {
        Err(BusError::BadAccess)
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
        self.used >= self.remaining || pending(self.lines, self.cpsr)
    }
    fn headroom(&self) -> Option<u64> {
        Some(self.remaining.saturating_sub(self.used))
    }
    fn stretch(&mut self, s: &Stretch<'_>) {
        self.used += s.before + s.after;
    }
}
impl StoreLog for Host<'_> {
    fn drain_dirty(&mut self, _sink: &mut dyn FnMut(u64)) {}
}
impl FastMem for Host<'_> {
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
}
