# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Streaming batches can be returned as Hugging Face dataset rows.
- The streaming reader reads Arrow IPC stream shards and Hugging Face dataset shards listed in `state.json`, and batches Arrow data by rows.

### Changed

- CSV and TSV columns are inferred per batch before mixed identifiers are converted.
- Packing keeps oversized sequences instead of dropping them.
- The package version now comes from `Cargo.toml` in both Rust and Python.

### Fixed

- Compressed Feather batches decode without losing rows.
- Small Arrow integers come back as Python `int`s in streaming batches.
- Arrow `LargeList` and `FixedSizeList` columns now yield Python lists in streaming batches.
- TSV files are read with a tab delimiter, and `.txt` files as plain text.
- JSON and JSONL columns stay aligned when some rows are missing fields.
- JSON and JSONL readers skip non-object rows (such as strings, numbers or arrays) with a warning, instead of turning JSONL lines into empty rows or dropping JSON array items silently.

## [0.2.0] - 2026-05-06

### Changed

- Errors from the Rust extension now raise specific Python exceptions (`FileNotFoundError`, `PermissionError`, `ValueError`, `IOError`, `RuntimeError`) with clearer messages.
- Python 3.13 is supported.

## [0.1.12] - 2026-01-05

### Added

- MkDocs documentation site.

## [0.1.10] - 2025-12-12

### Changed

- Project URLs and README point to `neul-labs/fast-axolotl`.

## [0.1.9] - 2025-12-11

### Fixed

- PyPI publishing workflow.

## [0.1.8] - 2025-12-11

### Fixed

- Linux aarch64 wheel build.

## [0.1.7] - 2025-12-11

### Fixed

- Wheel build configuration.

## [0.1.6] - 2025-12-11

### Changed

- Internal updates; no user-facing changes.

## [0.1.5] - 2025-12-11

### Fixed

- Linux aarch64 wheel build.

## [0.1.4] - 2025-12-11

### Fixed

- PyPI publishing workflow.

## [0.1.3] - 2025-12-11

### Changed

- Internal updates; no user-facing changes.

## [0.1.2] - 2025-12-11

### Changed

- Updated PyO3 and widened the supported Python versions.

## [0.1.1] - 2025-12-11

### Fixed

- macOS wheel builds.

## [0.1.0] - 2025-12-11

### Added

- First release: Rust extensions for Axolotl data pipelines with a streaming dataset reader (Parquet, Arrow, JSON, CSV), multi-threaded SHA256 hashing for deduplication, sequence packing and batch padding.

[Unreleased]: https://github.com/neul-labs/fast-axolotl/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.12...v0.2.0
[0.1.12]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.10...v0.1.12
[0.1.10]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/neul-labs/fast-axolotl/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/neul-labs/fast-axolotl/releases/tag/v0.1.0
