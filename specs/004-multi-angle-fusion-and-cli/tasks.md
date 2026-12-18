# Task Breakdown: Multi-Angle End Fusion & CLI Polish

| Field | Value |
| :--- | :--- |
| **Spec ID** | `004-multi-angle-fusion-and-cli` |
| **Plan Link** | [`plan.md`](./plan.md) |
| **Branch** | `004-multi-angle-fusion-and-cli` |
| **Updated** | `2026-12-18` |

**Legend**:
- `[P]` — Can execute in parallel with sibling `[P]` tasks in the same phase
- `[TDD]` — Test-first task (must be written and observed failing before implementing production code)
- `[EVAL]` — Golden dataset regression / overlay verification task

---

## Phase 1: Branch Setup, Specs & Interfaces
- [x] `T001` Create branch `004-multi-angle-fusion-and-cli` and verify `LICENSE` / `test_data/` are untouched
- [x] `T002` Author `spec.md`, `plan.md`, `tasks.md` and register `004` in `specs/README.md`
- [x] `T003` `[P]` Add `InsufficientMultiAngleViews`, `ScoredObservationInput`, `evaluate_point_ring_bounds`, and `score_observation_inputs` in `archery-core`
- [x] `T004` `[P]` Create stub `multi_angle.rs`, `pipeline::score_multi_angle`, and `overlay::render_multi_angle_debug_overlay` in `archery-core`

## Phase 2: Failing Tests (Red — Must Fail First)
- [x] `T005` `[TDD]` `[P]` Write failing unit & 3D-parallax integration tests in `crates/archery-core/tests/multi_angle_tests.rs`
- [x] `T006` `[TDD]` `[P]` Update `crates/archery-cli/tests/cli_contracts.rs` with `--multi-angle`, `--debug-dir`, and `Batch Summary` contract tests
- [x] `T007` Run `cargo test --workspace --offline` and confirm Phase 2 tests fail as expected (Red)

## Phase 3: Core Multi-Angle Fusion & Overlays (`archery-core` — Green)
- [x] `T008` Implement permutation-invariant cross-view clustering, ray triangulation, and conservative conflict/occlusion fusion in `multi_angle.rs`
- [x] `T009` Implement `score_multi_angle` in `pipeline.rs` and `render_multi_angle_debug_overlay` in `overlay.rs`
- [x] `T010` Verify `multi_angle_tests.rs` and all `archery-core` tests pass (Green)

## Phase 4: CLI Multi-Angle, Batch `--debug-dir` & Summary Formatting (`archery-cli`)
- [x] `T011` Add `--debug-dir`, wire `score --multi-angle` and batch `--debug-dir`, and map exit codes in `cli.rs` & `main.rs`
- [x] `T012` Upgrade `format_scoring_text` and implement `format_batch_text` + unit tests in `format.rs`
- [x] `T013` Verify all `cli_contracts.rs` and `archery-cli` tests pass (Green)

## Phase 5: Quality Gates, Visual Overlay Inspection & Regression Check
- [x] `T014` Run `cargo fmt --all -- --check`
- [x] `T015` Run `cargo clippy --workspace --all-targets --all-features --offline -- -D warnings`
- [x] `T016` Run `cargo test --workspace --offline`
- [x] `T017` `[EVAL]` Visually inspect generated `render_multi_angle_debug_overlay` PNG via `read_file` and verify `eval-dataset` (`dev-validation` & non-tuned `eval-holdout`) precision ≥ 99.0% + determinism
- [x] `T018` Run `cargo-deny --offline check`, finalize `specs/004-*` docs, and verify `LICENSE` / `test_data/` are untouched
