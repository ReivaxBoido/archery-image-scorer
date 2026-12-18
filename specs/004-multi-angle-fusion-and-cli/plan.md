# Implementation Plan: Multi-Angle End Fusion & CLI Polish

| Field | Value |
| :--- | :--- |
| **Spec ID** | `004-multi-angle-fusion-and-cli` |
| **Spec Link** | [`spec.md`](./spec.md) |
| **Status** | `Completed` |
| **Constitution Version** | `1.0.0` |
| **Author** | Maintainer + AI Architect |
| **Updated** | `2026-12-18` |

---

## 1. Constitution Compliance Check (Mandatory Gate)

Verify every item against [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md) before writing tasks or code:

- [x] **Precision-First (Art. I.1–I.2)**: Disagreements (`multi_angle_conflict`), unmatched single-view ghosts, and unresolved occlusions emit `?` with candidate scores; never lowers thresholds.
- [x] **Library-First Offline Core (Art. I.3, IV.1)**: `multi_angle.rs`, `pipeline::score_multi_angle`, `scoring::evaluate_point_ring_bounds` / `score_observation_inputs`, and `overlay::render_multi_angle_debug_overlay` live in `archery-core`; `archery-cli` remains a thin wrapper.
- [x] **Strictly CPU-Only & Deterministic (Art. IV.4)**: Pure CPU Rust with canonical coordinate sorting (not view-index sorting) for view-permutation invariance and byte-identical JSON.
- [x] **No Unapproved Native C++ CV Bindings (Art. IV.2)**: Zero native bindings; reuses `image` and `nalgebra` already in workspace.
- [x] **Zero Production `.unwrap()` / `.expect()` (Art. IV.1)**: Typed `ScorerError::InsufficientMultiAngleViews` (`thiserror`); `#![cfg_attr(test, allow(...))]` + workspace clippy deny enforced.
- [x] **Golden Dataset Split Hygiene (Art. V.1)**: `test_data/` raw `.jpg` files untouched; full `dev_validation` and non-tuned `eval_holdout` regression checks verified against `test_data/ground_truth.json`.
- [x] **AGPL-3.0 Dependency Audit (Art. VII.2)**: Zero new third-party dependencies added.
- [x] **Open `[NEEDS CLARIFICATION]` Items**: Zero remaining in `spec.md`.

---

## 2. Architecture & Module Design

### 2.1 Affected Crates & Modules
- `crates/archery-core/src/`:
  - `error.rs`: Add `ScorerError::InsufficientMultiAngleViews(usize)`.
  - `scoring.rs`: Expose `ScoredObservationInput`, `evaluate_point_ring_bounds`, and `score_observation_inputs` so upstream multi-angle conflicts retain `candidate_scores` for tight summary bounds.
  - `multi_angle.rs` *(new)*: `MultiAngleConfig`, `ViewArrowObservation`, `ViewObservationSet`, `FusedArrowDetail`, `MultiAngleFusionOutput`, and `fuse_multi_angle_observations`.
  - `pipeline.rs`: `MultiAngleArtifacts` and `score_multi_angle`.
  - `overlay.rs`: `render_multi_angle_debug_overlay`.
  - `lib.rs`: Public re-exports.
- `crates/archery-cli/src/`:
  - `cli.rs`: Add `--debug-dir <DIR>` on `Commands::Score`.
  - `format.rs`: Upgraded `format_scoring_text` (coords, reasons, candidate bounds) and `format_batch_text` (per-end + `Batch Summary`).
  - `main.rs`: Map `InsufficientMultiAngleViews` to exit `2`; implement `--multi-angle` and batch/single `--debug-dir` orchestration.

### 2.2 Algorithm & Fusion Rules
1. **Cross-View Clustering**:
   - Build edges between detections in distinct views when `||entry_a - entry_b|| <= association_radius_norm`, OR an abstained detection's shaft ray `(tail -> entry)` passes within `0.6 * association_radius_norm` of an unobstructed detection's `entry` with forward projection in `[-association_radius_norm, max_ray_extension_norm]`.
   - Sort edges strictly by `(cost, min_coord_key, max_coord_key)` and union-find merge while enforcing at most one detection per `view_index` in any cluster.
2. **Cluster Fusion & Abstention**:
   - Exclude views with `severe_target_distortion == true` (if none left, emit `SevereTargetDistortion`; if mixed, warn).
   - If `require_cross_view_support && valid_obs.len() < 2`, emit `?` (`upstream_abstain.unwrap_or(LowDetectionConfidence)`).
   - Filter clear observations (`upstream_abstain.is_none() && confidence >= scoring_cfg.min_confidence`). If empty, emit `?` preferring `OccludedEntryPoint`.
   - Compute inverse-variance weighted mean `p_mean` and `sigma_stat`. If ≥ 2 valid shaft rays intersect at `angle >= min_ray_intersection_angle_deg` within `[-0.04, max_ray_extension_norm]` and stay within `max_entry_disagreement_norm` of clear entries, blend ray triangulation.
   - Check `spread = max ||p_k - p_fused||` and compare per-view `evaluate_point_ring_bounds`. If `spread > max_entry_disagreement_norm` OR clear views disagree on confirmed ring, emit `?` with `MultiAngleConflict` + `candidate_scores = face.rings_between(innermost, outermost)`.
   - Otherwise fuse with `radial_uncertainty_norm = sigma_stat.hypot(spread).max(config.min_fused_uncertainty_norm)`.

---

## 3. Dependency & AGPL-3.0 License Audit

| Dependency / Artifact | Kind | Version | License | AGPL-3.0 Compatible? | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Existing workspace crates (`image`, `nalgebra`, `serde`, `thiserror`, `clap`, etc.) | Crate | Pinned in `Cargo.lock` | MIT / Apache-2.0 | Yes | Zero new crates added in Spec `004`. |

---

## 4. TDD & Golden-Dataset Evaluation Plan

1. **Unit & Integration Tests (`multi_angle_tests.rs`, `format.rs`)**: Ring-boundary uncertainty fusion, single- vs dual-view occlusion, `multi_angle_conflict` candidate ranges, unmatched single-view abstention, mixed/all distortion handling, 3D pinhole parallax synthetic pipeline, view-order permutation invariance, `--expected-arrows`, byte-identical JSON, and CLI text summary formatting.
2. **CLI Contract Tests (`cli_contracts.rs`)**: Exit code `2` for `< 2` multi-angle views and batch `--debug-image`, exit code `3` for blank multi-angle targets, exit code `0` for synthetic 3D parallax multi-angle & batch runs with `--debug-dir` / `--debug-image` outputs and clean stdout JSON / batch summaries.
3. **Golden Dataset Regression (`test_data/ground_truth.json`)**: Run `eval-dataset` on `dev-validation` and non-tuned `eval-holdout` confirming zero regression below `99.0%` precision and `determinism_verified == true`.

---

## 5. Debug Overlay Verification Plan

- Render `render_multi_angle_debug_overlay` from a 3D pinhole synthetic two-angle scene into `<artifact_dir>/scratch/spec004_multi_angle/` and visually inspect via `read_file` to verify ring alignment, per-view shaft vectors, green/amber reticles, and `MA TOT` badge legibility.

---

## 6. Risks & Re-Plan Triggers

- **Re-Plan Triggers**: Any failure in 3D pinhole synthetic target/arrow detection across camera views, unexpected regression on `test_data/` single-image evaluation, or unforeseen breaking contract change in existing `archery-cli` tests.
