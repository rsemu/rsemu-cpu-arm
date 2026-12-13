//! The AArch64 core's part of the trace's `cpu` channel: its translation
//! statistics, per instance (`core::trace::cpu` has the seam; this moved here
//! from `host::trace`).

use alloc::format;

use rsemu_core::error::Result;
use rsemu_core::hosts::HostObjects;
use rsemu_core::machine::{BuildOptions, Machine};
use rsemu_core::trace::Table;
use rsemu_core::trace::cpu::{TraceHook, capture, captured, emit, kebab, label, paths_of};

use super::a64::{CLASS, Cpu};

/// The hook this family's `register` adds to a catalog.
pub const HOOK: TraceHook = TraceHook::new("cpu-arm-a64", install, collect);

fn install(options: &mut BuildOptions) -> Result<()> {
    capture(options, CLASS.name, Cpu::from_props)
}

fn collect(machine: &Machine, hosts: &HostObjects, table: &mut Table) {
    let paths = paths_of(machine, CLASS.name);
    for (index, cpu) in captured::<Cpu>(hosts, CLASS.name).iter().enumerate() {
        let name = label(&paths, index);
        table.note(
            &name,
            &format!("engine={}", kebab(&format!("{:?}", cpu.engine()))),
        );
        let Some(stats) = cpu.jit_stats() else {
            continue;
        };
        let rows = [
            ("blocks", stats.blocks),
            ("compiled", stats.compiled),
            ("chained", stats.chained),
            ("translated", stats.translated),
            // A64 counts the two invalidation mechanisms apart, because a
            // single total lets one of them stop working while the other
            // holds the number up — a mutation pass demonstrated exactly
            // that. The sum is reported too, so the row means the same
            // thing it does on x86.
            ("invalidated", stats.smc + stats.smc_interpreted),
            ("invalidated.in-block", stats.smc),
            ("invalidated.interpreted", stats.smc_interpreted),
            ("retired", stats.retired),
            ("interpreted", stats.interpreted),
            ("fast-loads", stats.fast_loads),
            ("fast-stores", stats.fast_stores),
        ];
        emit(table, &name, &rows);
    }
}
