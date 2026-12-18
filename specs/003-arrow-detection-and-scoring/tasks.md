# Task Breakdown: Arrow Detection, Scoring Pipeline & Annotated Overlays

| Field | Value |
| :--- | :--- |
| **Spec ID** | `003-arrow-detection-and-scoring` |
| **Plan Link** | [`plan.md`](./plan.md) |
| **Branch** | `003-arrow-detection-and-scoring` |
| **Updated** | `2026-12-18` |

**Legend**:
- `[P]` — Can execute in parallel with sibling `[P]` tasks in the same phase
- `[TDD]` — Test-first task (must be written and observed failing before implementing production code)
- `[EVAL]` — Golden dataset / calibration benchmark task

---

## Phase 1: Module Stubs & Interfaces
- [x] `T001` Confirm branch `003-arrow-detection-and-scoring` is checked out and `LICENSE` / `test_data/` are untouched
- [x] `T002` `[P]` Create stub `arrow_detect.rs` (`ArrowDetector`, `ClassicalArrowDetector`, `ArrowDetectConfig`, `DetectedArrow`) and `pipeline.rs` (`score_image`, `score_batch`) in `archery-core`
- [x] `T003` `[P]` Add `render_scored_debug_overlay` stub in `overlay.rs` and `eval-dataset` CLI subcommand stub in `archery-cli`

## Phase 2: Synthetic Arrow Fixtures & Failing Tests (Red — Must Fail First)
- [x] `T004` `[TDD]` `[P]` Build synthetic arrow-on-target generator in `crates/archery-core/tests/` (angled shafts, orange nocks, white vanes, cast shadow V-lines, crossing shafts, punctures)
- [x] `T005` `[TDD]` `[P]` Write failing integration tests for `arrow_detect` & `pipeline` (entry-point localization vs. nock/shadow, line-cutter promotion, `?` abstention on occlusion/ambiguous polarity, `--expected-arrows N`, byte-identical JSON determinism)
- [x] `T006` `[TDD]` `[P]` Write failing `assert_cmd` CLI tests for end-to-end `score` (`--debug-image`, `--expected-arrows`, `--multi-angle` exit `3`) and `eval-dataset` (`--min-precision`, JSON output)
- [x] `T007` Run `cargo test --workspace --offline` and confirm Phase 2 tests fail as expected (Red)

## Phase 3: Core Arrow Detection, Pipeline & Scored Overlay (`archery-core` — Green)
- [x] `T008` Implement circular-arc median background subtraction and elongated ridge extraction / collinear merging in `arrow_detect.rs`
- [x] `T009` Implement shadow V-vertex rejection, nock/vane entry-point polarity scoring, occlusion & distortion abstention checks, and uncertainty estimation in `arrow_detect.rs`
- [x] `T010` Implement `pipeline.rs` (`score_image` / `score_batch`) combining Spec `002` geometry, Spec `003` arrow detection, and Spec `001` WA line-cutter scoring
- [x] `T011` Implement `render_scored_debug_overlay` with pure-Rust `5×7` bitmap font labels, shaft vectors, shaft-radius entry reticles, and highlighted `?` markers in `overlay.rs`
- [x] `T012` Verify all `archery-core` tests pass (`T005` Green)

## Phase 4: CLI Integration (`archery-cli`)
- [x] `T013` Wire end-to-end `score` (single & batch, `--debug-image`, `--multi-angle` guard) and `eval-dataset` (`--split`, `--expected-arrows-from-manifest`, `--debug-dir`, `--min-precision`) in `archery-cli`
- [x] `T014` Verify all `archery-cli` contract tests pass (`T006` Green)

## Phase 5: Verification, Calibration & Quality Gates (Mandatory)
- [x] `T015` Run `cargo fmt --all -- --check`
- [x] `T016` Run `cargo clippy --workspace --all-targets --all-features --offline -- -D warnings`
- [x] `T017` Run `cargo test --workspace --offline`
- [x] `T018` Run `cargo-deny --offline check`
- [x] `T019` `[EVAL]` Run `eval-dataset --split dev_validation` on the 7 `dev_validation` photos in `test_data/`, tune strictly on `dev_validation` + synthetic fixtures to achieve **≥ 99.0% non-`?` precision**, and visually inspect all 7 scored debug overlays via `read_file`
- [x] `T020` `[EVAL]` Run one-shot verification pass via `eval-dataset --split eval_holdout` (zero tuning on holdout) and inspect results & sample overlays
- [x] `T021` Update Spec `003` status/tasks and verify `LICENSE` and raw `.jpg` files in `test_data/` are untouched
