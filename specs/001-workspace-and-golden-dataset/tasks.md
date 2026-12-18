# Task Breakdown: Workspace, Core Scoring Engine, and Golden Dataset Harness

| Field | Value |
| :--- | :--- |
| **Spec ID** | `001-workspace-and-golden-dataset` |
| **Plan Link** | [`plan.md`](./plan.md) |
| **Branch** | `001-workspace-and-golden-dataset` |
| **Updated** | `2026-12-18` |

**Legend**:
- `[P]` — Can execute in parallel with sibling `[P]` tasks in the same phase
- `[TDD]` — Test-first task (must be written and observed failing before implementing production code)
- `[EVAL]` — Golden dataset / calibration benchmark task

---

## Phase 1: Toolchain, Workspace Skeleton & Fixtures
- [x] `T001` Confirm branch `001-workspace-and-golden-dataset` is checked out and `LICENSE` / `test_data/` are untouched
- [x] `T002` Install Rust via Homebrew (`brew install rustup`), initialize `stable` toolchain with `rustfmt` + `clippy`, and install `cargo-deny`
- [x] `T003` Initialize Cargo workspace files (`Cargo.toml`, `rust-toolchain.toml`, `deny.toml`, update `.gitignore` with `/target/`), `crates/archery-core/Cargo.toml`, and `crates/archery-cli/Cargo.toml`
- [x] `T004` `[P]` Add minimal compilable stub module signatures in `archery-core` and `archery-cli` (`todo!()` / unimplemented placeholders) so TDD tests compile and fail cleanly

## Phase 2: Failing Tests & Contracts (Red — Must Fail First)
- [x] `T005` `[TDD]` `[P]` Write failing unit tests for `target_face` (`wa_10_ring_full` normalized radii, color zones, invalid target diameter error)
- [x] `T006` `[TDD]` `[P]` Write failing unit & `proptest` tests for `scoring` (ring classification, `5.5 mm` & `9.3 mm` line-cutter promotion including `10` → `X`, uncertainty interval `?` with `candidate_scores`, `--expected-arrows N` padding & excess warnings, canonical sort invariance, byte-identical JSON determinism)
- [x] `T007` `[TDD]` `[P]` Write failing unit tests for `eval` (manifest schema/arithmetic validation, multiset matching, per-split precision & `?` rate calculations, precision `< 0.99` failure)
- [x] `T008` `[TDD]` `[P]` Write failing `assert_cmd` integration tests for `archery-image-scorer` (`validate-manifest`, `eval`, `score` arg validation, JSON vs text stdout/stderr separation, exit codes `0`/`2`/`3`)
- [x] `T009` Run `cargo test --workspace` and confirm Phase 2 tests fail as expected (Red)

## Phase 3: Core Library Implementation (`archery-core` — Green)
- [x] `T010` Implement `error.rs` (`ScorerError` via `thiserror`) and crate-level `#![deny(clippy::unwrap_used, clippy::expect_used)]`
- [x] `T011` Implement `target_face.rs` (`TargetFaceKind`, `TargetFaceSpec`, `RingZone`, `wa_10_ring_full`)
- [x] `T012` Implement `schema.rs` (`SCHEMA_VERSION = "1.0.0"`, `ScoringResult`, `ArrowResult`, `ScoreSummary`, `AbstainReason`, canonical ordering)
- [x] `T013` Implement `scoring.rs` (`ScoringConfig`, shaft diameter validation `(0.0, 9.3]`, radial line-cutter interval scoring, `--expected-arrows N`)
- [x] `T014` Implement `eval.rs` (`GroundTruthManifest`, `validate_manifest`, `evaluate_predictions`, `EvalReport`)
- [x] `T015` Verify all `archery-core` unit & `proptest` suites pass (`T005`–`T007` Green)

## Phase 4: CLI Wrapper (`archery-cli` — `archery-image-scorer`)
- [x] `T016` Implement `cli.rs` (`clap` derive definitions for `score`, `validate-manifest`, `eval`)
- [x] `T017` Implement `format.rs` (human-readable stdout summary highlighting `?` arrows/ranges and deterministic JSON serializer)
- [x] `T018` Implement `main.rs` with clean stdout/stderr stream separation and deterministic exit codes (`0`, `1`, `2`, `3`)
- [x] `T019` Verify all `archery-cli` contract tests pass (`T008` Green)

## Phase 5: Verification & Quality Gates (Mandatory)
- [x] `T020` Run `cargo fmt --all -- --check`
- [x] `T021` Run `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [x] `T022` Run `cargo test --workspace`
- [x] `T023` Run `cargo deny check` to verify AGPL-3.0 license & advisory compliance
- [x] `T024` `[EVAL]` Run `cargo run -p archery-cli -- validate-manifest test_data/ground_truth.json` and confirm all 13 local photos (79 arrows) pass validation
- [x] `T025` Verify `git status` shows no modifications to `LICENSE` or raw `.jpg` files in `test_data/`
