# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-cpu-arm` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.1.2](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.1.1...v0.1.2) - 2026-12-09

### Other

- run cargo-semver-checks again, against 0.1.1
## [0.1.1](https://github.com/rsemu/rsemu-cpu-arm/compare/v0.1.0...v0.1.1) - 2026-12-09

### Fixed

- ship v7m::liftdiff, which the test-support feature exposes

### Other

- skip cargo-semver-checks until 0.1.1 is the baseline
## [0.1.0](https://github.com/rsemu/rsemu-cpu-arm/releases/tag/v0.1.0) - 2026-12-09

### Added

- First release as a crate of its own, split out of [rsemu](https://github.com/rsemu/rsemu) (`docs/split/design.md`, Phase B). The code's history is rsemu's: see its changelog.
