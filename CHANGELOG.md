# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.1](https://github.com/toon-format/toon-rust/compare/v0.7.0...v0.7.1) - 2026-12-29

### Other

- fix README clone URL ([#99](https://github.com/toon-format/toon-rust/pull/99))

## [0.7.0](https://github.com/toon-format/toon-rust/compare/v0.6.1...v0.7.0) - 2026-10-12

### Added

- [**breaking**] support spec v4.4 ([#88](https://github.com/toon-format/toon-rust/pull/88))

## [0.6.1](https://github.com/toon-format/toon-rust/compare/v0.6.0...v0.6.1) - 2026-10-05

### Other

- *(deps)* Update dependencies and workflows ([#75](https://github.com/toon-format/toon-rust/pull/75))

## [0.6.0](https://github.com/toon-format/toon-rust/compare/v0.5.0...v0.6.0) - 2026-10-05

This release implements TOON spec v4.1 ([#79](https://github.com/toon-format/toon-rust/pull/79)).
The decoder and encoder were rewritten against the specification; every API change
below follows from that.

### Removed

Key folding and path expansion left the spec in v4.0. The options that drove them
are gone, with no replacement:

- `EncodeOptions::key_folding` and `EncodeOptions::flatten_depth`, plus the
  `with_key_folding` and `with_flatten_depth` builders
- `DecodeOptions::expand_paths` and `with_expand_paths`
- The `KeyFoldingMode` and `PathExpansionMode` enums

Decoder options are now exactly `strict` and `indent` (spec §13):

- `DecodeOptions::delimiter` and `with_delimiter` — the delimiter is detected from
  the input per §11.2. `EncodeOptions::with_delimiter` is unaffected.
- `DecodeOptions::coerce_types` and `with_coerce_types` — the old parser never read
  this field, so removing it changes no behaviour
- `decode_no_coerce` and `decode_no_coerce_with_options` — use `decode` and
  `decode_strict_with_options`

Four `ToonError` variants that no code path produced any more, with their
constructors. An exhaustive `match` on `ToonError` needs updating:

- `InvalidCharacter`, `UnexpectedEof`, `InvalidDelimiter`, `LengthMismatch`
- `ToonError::invalid_char`, `ToonError::length_mismatch` and
  `ToonError::length_mismatch_with_context`

### Changed

- `StreamingEncodeOptions` is removed and the `json_stream` signatures lost a
  parameter. v4.1 selects the encoded form from a value's whole shape, so no header
  can be written before its entire subtree has been read and bounded-memory
  streaming encode is no longer implementable. These functions now parse the input
  in full and run the in-memory encoder; they remain as I/O conveniences.

  ```rust
  // 0.5.0
  encode_json_reader(reader, &encode_options, &streaming_options)?;
  encode_json_stream(reader, writer, &encode_options, &streaming_options)?;

  // 0.6.0
  encode_json_reader(reader, &encode_options)?;
  encode_json_stream(reader, writer, &encode_options)?;
  ```

- `layout::FieldDescriptor::nested` changed from `Option<Box<NodeLayout>>` to
  `Option<Vec<FieldDescriptor>>`, so it can carry nested field groups (`layout`
  feature).
- Modules and items that were `pub` but never part of the documented API are gone:
  `decode::scanner`, `decode::expansion`, `decode::validation`, `encode::folding`,
  `encode::writer`, `encode::primitives`, `constants::STRUCTURAL_CHARS` and
  `utils::QuotingContext`.
- TUI internals behind the `cli` feature: the `Action` discriminants shifted and the
  `AppState::toggle_*` and flatten-depth methods are gone. These back the binary and
  have no library consumer.

### Added

- `utils::unescape_string` is now re-exported at the crate root.

### Fixed

- non-ASCII key quoting, quoted dotted keys, and arrays of empty objects ([#83](https://github.com/toon-format/toon-rust/pull/83))

### Other

- test feature combinations and commit `Cargo.lock` ([#84](https://github.com/toon-format/toon-rust/pull/84))
- tighten out-of-scope records ([#82](https://github.com/toon-format/toon-rust/pull/82))
- record out-of-scope decisions ([#80](https://github.com/toon-format/toon-rust/pull/80))

## [0.5.0](https://github.com/toon-format/toon-rust/compare/v0.4.6...v0.5.0) - 2026-05-22

### Added

- *(layout)* expose decoder layout metadata behind cargo feature ([#66](https://github.com/toon-format/toon-rust/pull/66))

### Other

- Deserialization failure for u64 values larger than i64::MAX ([#67](https://github.com/toon-format/toon-rust/pull/67))

## [0.4.6](https://github.com/toon-format/toon-rust/compare/v0.4.5...v0.4.6) - 2026-05-19

### Added

- Add JSON streaming encode support ([#65](https://github.com/toon-format/toon-rust/pull/65))

## [0.4.5](https://github.com/toon-format/toon-rust/compare/v0.4.4...v0.4.5) - 2026-03-30

### Fixed

- preserve exact text for unquoted string values (#62(Fixes #59, #60, #61))

## [0.4.4](https://github.com/toon-format/toon-rust/compare/v0.4.3...v0.4.4) - 2026-03-04

### Fixed

- array elements starting with number followed by text parsed as string ([#57](https://github.com/toon-format/toon-rust/pull/57))

## [0.4.3](https://github.com/toon-format/toon-rust/compare/v0.4.2...v0.4.3) - 2026-02-16

### Fixed

- inline array parser ([#54](https://github.com/toon-format/toon-rust/pull/54))

## [0.4.2](https://github.com/toon-format/toon-rust/compare/v0.4.1...v0.4.2) - 2026-02-16

### Fixed

- fixes bugs and spec alignment ([#52](https://github.com/toon-format/toon-rust/pull/52))

## [0.4.1](https://github.com/toon-format/toon-rust/compare/v0.4.0...v0.4.1) - 2025-12-20

### Added

- gate cli features ([#41](https://github.com/toon-format/toon-rust/pull/41))

### Other

- standardize CONTRIBUTING.md structure
- remove community health files (now using org defaults)
- update spec compliance issue-template

## [0.4.0](https://github.com/toon-format/toon-rust/compare/v0.3.7...v0.4.0) - 2025-11-25

### Added

- update to TOON v3.0 spec (breaking change) ([#36](https://github.com/toon-format/toon-rust/pull/36))

## [0.3.7](https://github.com/toon-format/toon-rust/compare/v0.3.6...v0.3.7) - 2025-11-21

### Fixed

- *(decode)* Handle unquoted strings with parentheses and preserve spacing ([#34](https://github.com/toon-format/toon-rust/pull/34))

### Other

- update TUI documentation ([#31](https://github.com/toon-format/toon-rust/pull/31))

## [0.3.6](https://github.com/toon-format/toon-rust/compare/v0.3.5...v0.3.6) - 2025-11-20

### Added

- implement tui with repl  ([#29](https://github.com/toon-format/toon-rust/pull/29))

## [0.3.5](https://github.com/toon-format/toon-rust/compare/v0.3.4...v0.3.5) - 2025-11-18

### Other

- incorrect delimiter parsing for non-active delimiters in arrays ([#24](https://github.com/toon-format/toon-rust/pull/24))

## [0.3.4](https://github.com/toon-format/toon-rust/compare/v0.3.3...v0.3.4) - 2025-11-17

### Other

- Update PR template and contributing guide for Rust ([#25](https://github.com/toon-format/toon-rust/pull/25))

## [0.3.3](https://github.com/toon-format/toon-rust/compare/v0.3.2...v0.3.3) - 2025-11-14

### Added

- implement generic encode and decode ([#22](https://github.com/toon-format/toon-rust/pull/22))

## [0.3.2](https://github.com/toon-format/toon-rust/compare/v0.3.1...v0.3.2) - 2025-11-13

### Other

- standardize license holders

## [0.3.1](https://github.com/toon-format/toon-rust/compare/v0.3.0...v0.3.1) - 2025-11-12

### Fixed

- *(decode)* prevent sibling fields from being added to nested objects
- *(encode)* correct indentation for nested objects in list items

### Other

- update inline doc
- update changelog

## [0.3.0](https://github.com/toon-format/toon-rust/compare/v0.2.4...v0.3.0) - 2025-11-11

### Added

- implement key folds and expansion in cli
- [**breaking**] implement TOON Spec v2.0 with v1.5 optional features

### Other

- update readme
- update readme

## [0.2.4](https://github.com/toon-format/toon-rust/compare/v0.2.3...v0.2.4) - 2025-11-11

### Fixed

- encoder handling arrays, tabular rows and objects
- validation and parser to handle all the edge cases

### Other

- update ci
- cargo lint
- add fixtures test
- update test assertions
- update string utils
- add spec fixtures

## [0.2.3](https://github.com/toon-format/toon-rust/compare/v0.2.2...v0.2.3) - 2025-11-07

### Fixed

- readme license section

## [0.2.2](https://github.com/toon-format/toon-rust/compare/v0.2.1...v0.2.2) - 2025-11-07

### Added

- implement toon cli and update readme

### Fixed

- cargo clippy
- quoting context update
- update strict validations

### Other

- update changelog

## [0.2.1](https://github.com/toon-format/toon-rust/compare/v0.2.0...v0.2.1) - 2025-11-06

### Other

- update release workflow ([#8](https://github.com/toon-format/toon-rust/pull/8))
