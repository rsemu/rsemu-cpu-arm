# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-cpu-arm` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.4.35](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.34...v0.4.35) - 2027-01-01

### Added

- expose host CLREX on both profiles and drop abandoned A32 address space reservations
- resolve host-mapped ARM data TLB misses inside translated blocks

### Other

- keep unaligned ARM loads translated with an external exclusive monitor
## [0.4.34](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.33...v0.4.34) - 2027-01-01

### Other

- avoid repeatedly dispatching tiny system-mode ARM blocks
- reject empty ARM7TDMI selections and document the binary transcoder
- run all nine A64 guests with N1 feature values and guest timer traps
## [0.4.33](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.32...v0.4.33) - 2027-01-01

### Added

- translate NEON integer comparisons and min/max across packed lanes
- expose ARM translation and memory statistics to device monitors
- *(arm)* translate VMOV word lanes and consecutive single-register pairs
- *(arm)* configure A-profile TLB capacity per CPU and benchmark page conflicts

### Fixed

- *(arm)* order data barriers across host threads and translate A32 and Thumb barriers
- *(arm)* discard stale translations and exclusive state when reattaching memory

### Other

- defer cold ARM process blocks and retry short translations sooner
- *(arm)* resume native RAM accesses when the last peer leaves
- *(arm)* keep unaligned scalar loads and stores in translated blocks
## [0.4.32](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.31...v0.4.32) - 2026-12-31

### Other

- *(arm)* specialize translated instruction checks for A32 and Thumb
## [0.4.31](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.30...v0.4.31) - 2026-12-31

### Fixed

- *(arm)* preserve pending resets and wake events through wire replay
## [0.4.30](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.29...v0.4.30) - 2026-12-31

### Added

- *(arm)* retain preloads and nonblocking hints in translated blocks

### Other

- *(arm)* skip register backups for single transfers and narrow Thumb ALU
## [0.4.29](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.28...v0.4.29) - 2026-12-31

### Other

- *(arm)* inline independent 1 KiB A-profile translations in native blocks
## [0.4.28](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.27...v0.4.28) - 2026-12-30

### Other

- *(aprofile)* keep four source guards per set across JIT calls
## [0.4.27](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.26...v0.4.27) - 2026-12-30

### Other

- *(v7m)* shorten narrow word accesses and classify fetch width once
- *(neon)* translate packed integer arithmetic, masks, shifts and VEXT
- *(arm)* keep Thumb IT groups together across translation windows
## [0.4.26](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.25...v0.4.26) - 2026-12-30

### Other

- *(aprofile)* translate NEON broadcasts, lane moves and bitwise operations
- *(aprofile)* lift whole-register NEON VLD1 and VST1 in ARM and Thumb-2
## [0.4.25](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.24...v0.4.25) - 2026-12-27

### Fixed

- *(cpu-arm)* give the SC300 the CPUID read from silicon
## [0.4.24](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.23...v0.4.24) - 2026-12-26

### Fixed

- *(cpu-arm)* publish no inline table under an unstamped MMU, and test the guards nothing held

### Other

- *(cpu-arm)* why the v7-M and A64 hosts take no jump table and no tick plan
- *(cpu-arm)* mark the dirty log once a unit, and run VFP in blocks
## [0.4.23](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.22...v0.4.23) - 2026-12-26

### Fixed

- build the A64 core alone
## [0.4.22](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.21...v0.4.22) - 2026-12-25

### Added

- *(cpu-arm)* publish the bit-band windows under rsemu-core's own id

### Other

- *(cpu-arm)* make plain-RAM loads and stores in generated A-profile code
- *(cpu-arm)* jump between blocks and count ticks in generated A-profile code
- *(cpu-arm)* build and lint the M-profile tests under two more feature subsets
## [0.4.21](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.20...v0.4.21) - 2026-12-24

### Added

- *(cpu-arm)* stop before an access on the AArch32 A profile
- *(cpu-arm)* stop before an access on the M profile
- *(cpu-arm)* stop before an access on A64

### Other

- *(cpu-arm)* keep the stop-before bookkeeping off the unwatched path
- *(cpu-arm)* stopping before an access on the three cores
- *(cpu-arm)* keep the M-profile stop-before tests clean under the feature subsets
## [0.4.20](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.19...v0.4.20) - 2026-12-24

### Added

- *(cpu-arm)* let an M-profile core say whether it decodes the bit-band alias
- *(cpu-arm)* a generic-timer counter the embedder supplies and cores share

### Fixed

- *(cpu-arm)* answer Identity from debug_translate while the AArch32 MMU is off

### Other

- *(cpu-arm)* the interpreter column as measured on the finished branch
- *(cpu-arm)* keep the counter source off the per-instruction path
- *(cpu-arm)* resolve the counter module's links in its own scope
- *(cpu-arm)* what an A-profile block holds now, and the measurements
- *(cpu-arm)* translate PC writes, table branches, multiplies and conditional accesses on the A profile
- *(cpu-arm)* Thumb-2 rows for calls, switches, conditional accesses and multiplies
## [0.4.19](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.18...v0.4.19) - 2026-12-24

### Added

- *(cpu-arm)* the reciprocal family, FCVTXN and the last scalar forms of base A64 Advanced SIMD

### Fixed

- *(cpu-arm)* keep the A64 operation numbering when rows are added
- *(cpu-arm)* DC CVAP is UNDEFINED on an A64 part without FEAT_DPB

### Other

- *(cpu-arm)* loads and stores in translated A-profile blocks
- *(cpu-arm)* translate Thumb-2 blocks on the A profile
- *(cpu-arm)* Thumb-2 workloads on the Cortex-A53 SIMD preset
- *(cpu-arm)* keep the A64 generic timer's outputs until the cycle they change on
- *(cpu-arm)* keep the AArch32 generic timer's outputs until the cycle they change on
## [0.4.18](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.17...v0.4.18) - 2026-12-23

### Added

- *(cpu-arm)* CRC32 and the Cryptographic Extension on the AArch32 Cortex-A53
- *(cpu-arm)* execute the A64 compare-and-swap pair
- *(cpu-arm)* observe the aarch32 a profile's memory accesses
- *(cpu-arm)* observe the M profile's memory accesses

### Fixed

- *(cpu-arm)* hand every synchronous exception to a consumer that takes faults
- *(cpu-arm)* let either counter enable open CNTFRQ_EL0 to EL0

### Other

- *(cpu-arm)* list every base Advanced SIMD form the A64 core still lacks
- *(cpu-arm)* keep the cryptographic arithmetic beside both cores
- *(cpu-arm)* name the case tuple of the EL0 exit table
- *(cpu-arm)* sweep the encodings of every feature the max part advertises
- *(cpu-arm)* describe the access observer on the 32-bit cores
## [0.4.17](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.16...v0.4.17) - 2026-12-23

### Added

- *(cpu-arm)* stop an A64 core the machine runs when its access observer asks
- *(cpu-arm)* answer the Cortex-A53's AArch32 debug registers through CP14
- *(cpu-arm)* implement DC ZVA on the A64 core

### Other

- *(cpu-arm)* pin that the AArch32 and M-profile cores observe no accesses
## [0.4.16](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.15...v0.4.16) - 2026-12-21

### Added

- *(cpu-arm)* let a consumer observe the A64 guest's loads and stores
## [0.4.15](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.14...v0.4.15) - 2026-12-21

### Added

- *(cpu-arm)* complete AArch32 Advanced SIMD and the Armv8 scalar floating point
- *(cpu-arm)* execute A53 scalar fused multiply-add in AArch32
- *(cpu-arm)* add AArch32 VSWP, VTRN, VUZP and VZIP
- *(cpu-arm)* load and store AArch32 SIMD lanes and broadcast structures
- *(cpu-arm)* widen and narrow AArch32 integer SIMD lanes
- *(cpu-arm)* support AArch32 integer VPADD, VPMIN and VPMAX
- *(cpu-arm)* execute AArch32 VREV on D and Q registers

### Fixed

- *(cpu-arm)* keep the sign of a NaN converted to an alternative half
- *(cpu-arm)* implement AArch32 acquire and release transfers on Cortex-A53

### Other

- *(cpu-arm)* share the saturating and shifting lane helpers with AArch32
## [0.4.14](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.13...v0.4.14) - 2026-12-20

### Added

- *(cpu-arm)* implement AArch32 SIMD table lookups and lane copies
- *(cpu-arm)* implement AArch32 SIMD core and scalar transfers
- *(cpu-arm)* add an opt-in AArch32 integer SIMD subset
## [0.4.13](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.12...v0.4.13) - 2026-12-20

### Fixed

- *(cpu-arm)* answer Cortex-A53 AArch32 debug ID probes
- *(cpu-arm)* verify the A-profile GDB map against v8 snapshots
## [0.4.12](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.11...v0.4.12) - 2026-12-20

### Added

- *(cpu-arm)* support optional M-profile integrity observers
- *(cpu-arm)* add a Cortex-A53 AArch32 subset and Generic Timer

### Fixed

- *(cpu-arm)* preserve the Arm1176 system discriminant

### Other

- *(cpu-arm)* share the Generic Timer comparator and edge arithmetic
## [0.4.11](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.10...v0.4.11) - 2026-12-20

### Added

- *(cpu-arm)* translate ARM and Thumb-1 integer and media blocks

### Other

- *(cpu-arm)* share 32-bit integer IR operations across profiles
## [0.4.10](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.9...v0.4.10) - 2026-12-20

### Other

- *(cpu-arm)* reuse Cortex-M interrupt arbitration with SEVONPEND
## [0.4.9](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.8...v0.4.9) - 2026-12-20

### Fixed

- *(cpu-arm)* sample SysTick COUNTFLAG at the control register load
## [0.4.8](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.7...v0.4.8) - 2026-12-20

### Added

- *(cpu-arm)* service selected Thumb self-branches within a scheduler budget
## [0.4.7](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.6...v0.4.7) - 2026-12-20

### Added

- *(cpu-arm)* configure ARMv6-M interrupt lines and multiplier timing

### Fixed

- *(cpu-arm)* account for device waits on M-profile fetches and vectors
## [0.4.6](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.5...v0.4.6) - 2026-12-14

### Fixed

- *(cpu-arm)* allow nested ARMv6-M returns to Thread mode
## [0.4.5](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.4...v0.4.5) - 2026-12-14

### Fixed

- *(cpu-arm)* preserve A64 opcode and format discriminants
- *(cpu-arm)* preserve input denormal flags in fixed conversions and fused multiply-add
- *(cpu-arm)* implement missing A64 SIMD arithmetic and fixed conversions
## [0.4.4](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.3...v0.4.4) - 2026-12-13

### Fixed

- *(cpu-arm)* route native A64 accesses through guarded shared RAM
- *(arm)* guard exclusive commits and validate both STXP elements

### Other

- *(cpu-arm)* avoid copying pending bits in the Cortex-M loop
- *(cpu-arm)* reuse unchanged Cortex-M exception arbitration
## [0.4.3](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.2...v0.4.3) - 2026-12-13

### Other

- *(arm)* check plain releases at supported RAM widths
## [0.4.2](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.1...v0.4.2) - 2026-12-13

### Other

- publish releases using crates.io trusted publishing
- resolve links when building one feature at a time
- import APIs directly from their owning crates
- align contributor guidance with the split repositories
- show a runnable catalog example and the local checkout layout
- link A64 atomicity results to the core threading guide
## [0.4.1](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.4.0...v0.4.1) - 2026-12-13

### Added

- *(machine)* register the family version with the catalog
- expose the crate version for snapshot metadata

### Other

- require rsemu-core 0.2.3 for versioned registration
## [0.4.0](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.3.0...v0.4.0) - 2026-12-12

### Added

- *(cpu-arm)* FEAT_BF16 in the A64 core
- *(cpu-arm)* FEAT_FHM in the A64 core
- *(cpu-arm)* FEAT_FP16 and FPCR.AHP in the A64 core
- *(cpu-arm)* Cpu::flush_tlb on the A64 core
- *(cpu-arm)* A64 scalar floating-point multiplies by element and FMULX

### Fixed

- *(cpu-arm)* take the CPACR_EL1 trap on every A64 extension that uses the SIMD&FP registers
- *(cpu-arm)* collect the A64 step's exit before a zero-tick break
- *(cpu-arm)* raise decode-time UNDEFINED ahead of the A64 SP alignment check
- *(cpu-arm)* strip the tag from an A64 branch target
- *(cpu-arm)* key A64 blocks on the whole feature set

### Other

- *(cpu-arm)* name the PSCI power device instead of linking across crates
## [0.3.0](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.2.2...v0.3.0) - 2026-12-12

### Added

- *(cpu-arm)* FEAT_I8MM in the A64 core
- *(cpu-arm)* give Neoverse N1 its Armv8.2 extensions
- *(cpu-arm)* FEAT_FCMA in the A64 core
- *(cpu-arm)* FEAT_FRINTTS in the A64 core
- *(cpu-arm)* FEAT_JSCVT in the A64 core
- *(cpu-arm)* FEAT_SB and FEAT_DPB in the A64 core
- *(cpu-arm)* FEAT_FlagM and FEAT_FlagM2 in the A64 core
- *(cpu-arm)* FEAT_LRCPC and FEAT_LRCPC2 in the A64 core
- *(cpu-arm)* FEAT_RDM and FEAT_DotProd in the A64 core
- *(cpu-arm)* FEAT_SHA512 and FEAT_SHA3 in the A64 core
- *(cpu-arm)* FEAT_SHA1 and FEAT_SHA256 in the A64 core
- *(cpu-arm)* FEAT_AES and FEAT_PMULL in the A64 core
- *(cpu-arm)* make the A64 Features and Feat non-exhaustive
- *(cpu-arm)* let the host flush the A-profile core's TLB
- *(cpu-arm)* SP alignment checking and top-byte ignore in translation
- *(cpu-arm)* the long and saturating multiplies by element
- *(cpu-arm)* pointer authentication in the A64 core

### Fixed

- *(cpu-arm)* make the A-profile exclusive pair atomic across host threads
- *(cpu-arm)* report a prefetch abort that charged no cycles

### Other

- *(cpu-arm)* print the scalar SQRDMLAH by element through the base format
- *(cpu-arm)* every engine agrees on extension code, and parts report what they decode
- *(cpu-arm)* say pointer authentication is implemented and why it is not lifted
- *(cpu-arm)* pointer authentication on the core, the engines and the differential harness
- run a64_lse_atomicity on wasm32-wasip1-threads
- point links that left with the split at their homes
## [0.2.2](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.2.1...v0.2.2) - 2026-12-12

### Other

- move the A64 engine, lift differential and LSE atomicity tests from rsemu
- forward rsemu-core's `ram-wide`
- run the translated engines on a native aarch64 runner
- point v7m_dispatch at rsemu-dev-stm32's v7m_board_dispatch
- point the usage snippet at the 0.2 series
- move the a64, arm32 and v7m dispatch benches here from rsemu
- move the `a64_lift` fuzz target here from rsemu
## [0.2.1](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.2.0...v0.2.1) - 2026-12-11

### Other

- carry tztests.s and point its generator at this crate's paths
## [0.2.0](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.1.1...v0.2.0) - 2026-12-11

### Added

- *(cpu-arm-v7m)* hand SVC, BKPT and faults out through ExitingCore
- *(cpu-arm)* level-3 syscall exits for the 32-bit A-profile core

### Fixed

- *(cpu-arm)* end an A-profile or AArch64 core's budget at an event a device takes on mid-round

### Other

- start the 0.2 series with rsemu-core 0.2
- ask for every rsemu crate at 0.2
- run cargo-semver-checks again, against 0.1.1
## [0.1.1](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.1.0...v0.1.1) - 2026-12-09

### Fixed

- ship v7m::liftdiff, which the test-support feature exposes

### Other

- skip cargo-semver-checks until 0.1.1 is the baseline
## [0.1.0](https://github.com/rsemu/rsemu-cpu-arm/releases/tag/v0.1.0) - 2026-12-09

### Added

- First release as a crate of its own, split out of [rsemu](https://github.com/rsemu/rsemu) (`docs/split/design.md`, Phase B). The code's history is rsemu's: see its changelog.
