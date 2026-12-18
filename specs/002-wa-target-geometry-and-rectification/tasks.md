# Task Breakdown: World Archery Target Geometry & Homography Rectification

| Field | Value |
| :--- | :--- |
| **Spec ID** | `002-wa-target-geometry-and-rectification` |
| **Plan Link** | [`plan.md`](./plan.md) |
| **Branch** | `002-wa-target-geometry-and-rectification` |
| **Updated** | `2026-12-18` |

**Legend**:
- `[P]` — Can execute in parallel with sibling `[P]` tasks in the same phase
- `[TDD]` — Test-first task (must be written and observed failing before implementing production code)
- `[EVAL]` — Golden dataset / calibration benchmark task

---

## Phase 1: Dependencies, Errors & Module Stubs
- [x] `T001` Confirm branch `002-wa-target-geometry-and-rectification` is checked out and `LICENSE` / `test_data/` are untouched
- [x] `T002` Add `image` (no default features; `jpeg`, `png`, `webp`), `nalgebra`, `rand`, and `rand_chacha` to `Cargo.toml` / `crates/archery-core/Cargo.toml`, fetch crates, and verify `cargo deny check` passes
- [x] `T003` `[P]` Add `TargetDetectionFailed` and `ImageDecode` variants to `ScorerError` and stub modules `geometry.rs`, `target_detect.rs`, and `overlay.rs` in `archery-core`
- [x] `T004` `[P]` Add `InspectTarget` CLI subcommand stub in `archery-cli`

## Phase 2: Synthetic Fixtures & Failing Tests (Red — Must Fail First)
- [x] `T005` `[TDD]` `[P]` Build a pure-Rust synthetic warped WA target image generator helper in `crates/archery-core/tests/` (supporting perspective skew, edge cropping, punctures, shadows, and distractor clutter)
- [x] `T006` `[TDD]` `[P]` Write failing unit & `proptest` tests for `geometry` (DLT homography round-trip, inverse projection accuracy, bilinear rectification)
- [x] `T007` `[TDD]` `[P]` Write failing integration tests for `target_detect` (clean skewed target recovery `< 0.008` radial error, cropped outer rings, synthetic shafts/shadows/blue distractors, non-target `TargetDetectionFailed`, severe distortion flag, byte-identical determinism)
- [x] `T008` `[TDD]` `[P]` Write failing CLI contract tests for `inspect-target` (`--debug-image`, `--rectified-image`, `--format json`, exit code `3` on blank image, exit code `2` on missing file)
- [x] `T009` Run `cargo test --workspace` and confirm Phase 2 tests fail as expected (Red)

## Phase 3: Core CV & Geometry Implementation (`archery-core` — Green)
- [x] `T010` Implement `geometry.rs` (`Homography`, normalized DLT, 4-corner projective parameterization, bilinear `rectify_image`)
- [x] `T011` Implement illumination-robust color classifier and Gold/Red core-anchored connected-component selector in `target_detect.rs`
- [x] `T012` Implement concentric boundary extraction (with image-border exclusion), deterministic `ChaCha8Rng` RANSAC, Huber-weighted Gauss-Newton/LM refinement, and quality/distortion metrics in `target_detect.rs`
- [x] `T013` Implement `overlay.rs` (crisp concentric ring & center crosshair rendering on both reprojected source and `1024×1024` rectified `RgbImage`s)
- [x] `T014` Verify all `archery-core` geometry, detection, and overlay tests pass (`T006`–`T007` Green)

## Phase 4: CLI `inspect-target` Integration (`archery-cli`)
- [x] `T015` Implement `inspect-target` dispatch, text/JSON formatting, PNG debug/rectified file output, and exit code `3` mapping for `TargetDetectionFailed`
- [x] `T016` Verify all `archery-cli` contract tests pass (`T008` Green)

## Phase 5: Verification, Visual Inspection & Quality Gates (Mandatory)
- [x] `T017` Run `cargo fmt --all -- --check`
- [x] `T018` Run `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [x] `T019` Run `cargo test --workspace`
- [x] `T020` Run `cargo deny check` to verify AGPL-3.0 license & advisory compliance
- [x] `T021` `[EVAL]` Run `inspect-target` on all 7 `dev_validation` photos in `test_data/`, verify `inlier_rmse_norm <= 0.015`, and visually inspect generated `--debug-image` and `--rectified-image` PNGs via `read_file`
- [x] `T022` `[EVAL]` Run one-shot verification pass on the 6 `eval_holdout` photos (without tuning thresholds on holdout) and inspect overlays
- [x] `T023` Update Spec `002` status/tasks and confirm `LICENSE` and `test_data/` raw `.jpg` files are untouched
