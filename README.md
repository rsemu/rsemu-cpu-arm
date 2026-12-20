# rsemu-cpu-arm

[![CI](https://github.com/rsemu/rsemu-cpu-arm/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-cpu-arm/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-cpu-arm.svg)](https://crates.io/crates/rsemu-cpu-arm)
[![docs.rs](https://img.shields.io/docsrs/rsemu-cpu-arm)](https://docs.rs/rsemu-cpu-arm)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

ARM (A64, A-profile AArch32, v6-M/v7-M/v8-M) CPU core for the rsemu emulator.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

Add these dependencies to `Cargo.toml`.

```toml
[dependencies]
rsemu-core = "0.2"
rsemu-cpu-arm = { version = "0.4", features = ["cpu-arm-a64"] }
```

Put this in `src/main.rs` and run `cargo run` to check the registered classes.

```rust
use rsemu_core::machine::Catalog;

fn main() -> rsemu_core::Result<()> {
    let mut catalog = Catalog::new();
    rsemu_cpu_arm::register(&mut catalog)?;
    assert!(catalog.registry().get("cpu.arm.a64").is_some());
    Ok(())
}
```

Component features include `cpu-arm-a64`, `cpu-arm-a64-lift`,
`cpu-arm-aprofile`, `cpu-arm-aprofile-lift`, `cpu-arm-aprofile-vfp`, `cpu-arm-v6m`, `cpu-arm-v7m`,
`cpu-arm-v7m-fp`, `cpu-arm-v7m-lift`, `cpu-arm-v8m`.
The only default feature is `std`. See [Cargo.toml](Cargo.toml) for the full
feature list. For a `no_std` build with `alloc`, set `default-features = false`
on both dependencies and keep the component features you need.

The rsemu dependencies declared by this crate are `rsemu-float`, `rsemu-core`,
`rsemu-ir`, `rsemu-jit`.

## A-profile execution

The default `cpu.arm` engine is `interp`. Enable `cpu-arm-aprofile-lift`
and set `engine = "jit-host"` to translate hot ARM and Thumb-1 arithmetic
and branch sequences, including ARMv6 media operations. Add `jit-x86` on
x86-64 Linux or `jit-arm64` on AArch64 Linux or macOS for native code.
Without a native backend the same IR runs portably. `engine = "jit"`
selects portable IR explicitly.

Data memory accesses, page walks, exceptions, interworking, coprocessor
instructions and Thumb-2 are interpreted. Single stepping always uses the
interpreter. Snapshots can be restored on another engine. Workloads dominated
by short blocks or device accesses may run faster with `interp`.

Compare the engines on the same instruction stream and final state with

```sh
cargo bench --bench arm32_dispatch --features cpu-arm-aprofile-lift,jit-x86 -- --engine interp
cargo bench --bench arm32_dispatch --features cpu-arm-aprofile-lift,jit-x86 -- --engine jit-host
```

### Cortex-A53 in AArch32

With `cpu-arm-aprofile-vfp`, select `cpu = "cortex-a53-a32"` on
`cpu.arm`. The supported subset includes A32 and T32 through ARMv7-A,
integer divide, short-descriptor translation and VFPv3-D32. Both A53
presets also support the Armv8-A acquire/release instructions in A32
and T32. LDA and STL transfer bytes, halfwords or words. LDAEX and
STLEX use the exclusive monitor and also support doublewords.
Both presets also implement scalar VFMA, VFMS, VFNMA and VFNMS for
single and double precision. Other VFPv4 extensions remain unadvertised.
The part reports its own MIDR and the implemented feature subset.
AArch64 transitions, EL2, EL3, LPAE and Advanced SIMD are outside it.
CP14 supports AArch32 debug identification reads for kernel discovery.
Debug controls and breakpoint events are unimplemented, so the core
leaves `ID_DFR0.CopDbg` clear.

The physical and virtual Generic Timer counters share an epoch and
have zero offset. Set `cntfrq` in Hz (default 1 GHz) and `cntdiv` in
core cycles per counter tick (default 1). The active-high outputs
`cntp` and `cntv` drive the CPU IRQ directly unless routed to an
interrupt controller. Set a distinct `cpu-id` on each sibling.
Cores in the same machine and `cluster-id` exchange SEV events and
inner-shareable TLB invalidations.

### Optional AArch32 integer SIMD

Enable `cpu-arm-aprofile-neon` and select `cpu = "cortex-a53-a32-simd"`
on `cpu.arm` or use `Config::CORTEX_A53_A32_SIMD`. This preset requires
its own CP15. The normal A53, A9 and ARM1176 presets keep their existing
behavior. SIMD shares the VFP register file and snapshot layout. Access
requires CPACR permissions for CP10 and CP11, both disable bits clear
and FPEXC.EN set. Both translated engines use interpreter fallback.

The subset follows Arm DDI 0406C A7.4, A7.7, A7.8, A8.8 and B1.11.1 for A32
and T32. It handles these forms.

- Three-register logical operations, including bit selection and insertion.
- Integer VADD, VSUB, VMUL, VMLA, VMLS, VCEQ, VCGE, VCGT, VTST, VMAX and
  VMIN. Only VADD and VSUB accept 64-bit integer elements.
- VMOV, VMVN, VORR and VBIC with modified immediates.
- VDUP from a core register or vector lane, and VMOV between a core register and a lane.
- Byte table lookups (VTBL and VTBX) and extraction (VEXT) across vectors.
- VREV16, VREV32 and VREV64 within each D or Q register.
- VSWP, VTRN, VZIP and VUZP on D and Q registers.
- Integer VPADD, VPMIN and VPMAX on pairs of 8, 16 or 32-bit lanes.
- VMOVL, VMOVN, VSHLL, VSHRN and VRSHRN, including full-width shifts.
- VLD1–VLD4 into a single lane or all lanes, and VST1–VST4 from one lane.
- VLD1 and VST1 of one to four consecutive D registers with optional
  post-indexing, including alignment and memory faults.

Other Advanced SIMD operations, including vector floating-point arithmetic
and saturating operations, raise Undefined. MVFR1 keeps all Advanced SIMD
fields clear because the preset lacks complete NEON instruction groups.

## Developing

Clone [rsemu-dev](https://github.com/rsemu/rsemu-dev) and run these commands
from its root.

```sh
./clone-all.sh
cd crates/rsemu-cpu-arm
cargo test --all-features
```

The script checks out the crates side by side and writes
`crates/.cargo/config.toml`. Run Cargo inside the crate directory to use
the local dependencies. Each checkout has its own Git history.

See [the project guidelines](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md)
for design rules, source provenance and commit conventions.

## License

MIT. See [LICENSE](LICENSE).
