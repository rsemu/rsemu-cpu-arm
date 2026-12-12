# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-cpu-arm` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.3.0](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.2.2...v0.3.0) - 2026-12-12

### Added

- *(cpu-arm)* SP alignment checking and top-byte ignore in translation
- *(cpu-arm)* the long and saturating multiplies by element
- *(cpu-arm)* pointer authentication in the A64 core

### Other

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
