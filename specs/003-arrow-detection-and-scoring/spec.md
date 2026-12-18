# Feature Specification: Arrow Detection, Scoring Pipeline & Annotated Overlays

| Field | Value |
| :--- | :--- |
| **Spec ID** | `003-arrow-detection-and-scoring` |
| **Branch** | `003-arrow-detection-and-scoring` |
| **Status** | `Implemented` |
| **Constitution Version** | `1.0.0` |
| **Created** | `2026-12-18` |
| **Updated** | `2026-12-18` |

---

## 1. Summary & Goal

Implement an extensible `ArrowDetector` library interface and a **pure-Rust, offline, CPU-only, deterministic** classical CV arrow-shaft and entry-point localizer operating on rectified `1024×1024` WA target images (`Spec 002`), wire the end-to-end single-image and batch `archery-image-scorer score` pipeline (target detect → rectify → arrow detect → WA line-cutter & `?` scoring → annotated scored debug overlays), and add an automated end-to-end `eval-dataset` benchmark command measuring **≥ 99.0% non-`?` precision** and `?` abstention rate against `test_data/ground_truth.json`.

---

## 2. User Scenarios & Acceptance Criteria

### Scenario 1: End-to-End Single-Image & Batch Scoring (`score`)
- **Given**: One or more photos of a `wa_10_ring_full` target face with embedded arrows.
- **When**: `archery-image-scorer score <IMAGE>... [--expected-arrows <N>] [--shaft-diameter-mm 5.5] [--debug-image <PATH>] [--format text|json]` is invoked.
- **Then**:
  - Single image mode emits one `ScoringResult` (`schema_version = "1.0.0"`, `mode = "single"` or `"batch"` when multiple images are provided) in clean text or JSON on `stdout`, diagnostics on `stderr`, and exits `0` (even when `?` arrows are emitted).
  - Each detected arrow includes deterministic `id`, `score` (`"X"`, `"10"`..`"1"`, `"M"`, `"?"`), `points`, `is_x`, `confidence`, `target_plane_xy`, `abstain_reason`, and `candidate_scores` (when `ambiguous_line_cutter`), plus exact `summary` totals and `min_possible_total`–`max_possible_total`.

### Scenario 2: Entry-Point Localization vs. Nocks, Fletchings & Cast Shadows
- **Given**: Arrows entering the target at steep or shallow angles with visible shafts, orange nocks, white vanes, and dark cast shadows extending across lower/adjacent rings.
- **When**: The arrow detector localizes arrows on the rectified target plane.
- **Then**:
  - Scoring evaluates ONLY the **arrow-to-target-face entry point** (`target_plane_xy`)—never nocks, fletchings, mid-shaft midpoints, or cast shadows.
  - Cast shadows sharing a "V" vertex with an embedded shaft are rejected rather than double-counted as extra arrows.
  - Combined radial uncertainty $\sigma_{\text{pos}} = \sqrt{\sigma_{\text{hom}}^2 + \sigma_{\text{tip}}^2}$ propagates into Spec `001`'s World Archery line-cutter evaluator (`5.5 mm` default shaft diameter).

### Scenario 3: Precision-First Abstention ("Never Guess")
- **Given**: Any of the following conditions:
  - Uncertainty $\sigma_{\text{pos}}$ straddles a ring boundary (`ambiguous_line_cutter`),
  - Entry polarity (which end of a detected segment is the tip vs. nock) is ambiguous (`low_detection_confidence`),
  - Another shaft/fletching passes over or within occlusion clearance of a candidate entry tip (`occluded_entry_point`),
  - `TargetGeometryReport.severe_target_distortion == true` (`severe_target_distortion`),
  - Fewer than `--expected-arrows N` arrows are confirmed (`missing_expected_arrow`).
- **When**: The pipeline evaluates the image.
- **Then**: The system emits `?` with the appropriate `abstain_reason` rather than guessing, preserving **≥ 99.0%** precision on all non-`?` calls.

### Scenario 4: Annotated Scored Debug Overlay (`--debug-image`)
- **Given**: `score <IMAGE> --debug-image <PATH>` (single-image mode).
- **When**: Scoring succeeds.
- **Then**: A crisp PNG debug overlay is saved showing concentric WA rings, detected shaft segments, shaft-radius reticles at each localized entry point, bitmap score badges (`id:score`), and high-visibility warning markers on `?` arrows so humans can audit every score immediately.
  *(If `--debug-image` is passed alongside multiple batch images, reject cleanly with `exit 2` requesting single-image mode or use `eval-dataset --debug-dir`.)*

### Scenario 5: End-to-End Golden Dataset Benchmark (`eval-dataset`)
- **Given**: `archery-image-scorer eval-dataset --manifest <PATH> [--split dev_validation|eval_holdout|all] [--expected-arrows-from-manifest] [--debug-dir <DIR>] [--min-precision 0.99] [--format text|json]`.
- **When**: Executed against a ground-truth manifest (such as `test_data/ground_truth.json`).
- **Then**: Runs the full end-to-end scoring pipeline across the selected split, checks JSON determinism, outputs `EvalReport` (`non_uncertain_precision`, `abstention_rate`, `abstain_reason_counts`, `passed`), optionally writes per-image debug overlays into `--debug-dir`, and exits `0` if `passed` or `1` if precision `< --min-precision`.

### Scenario 6: `--multi-angle` Explicit Guard
- **Given**: `archery-image-scorer score --multi-angle <IMG1> <IMG2>`.
- **When**: Invoked prior to Spec `004`.
- **Then**: Exits `3` with a clear message stating multi-angle geometric fusion is scheduled for Spec `004` rather than silently scoring only one view.

---

## 3. Archery Domain & Real-World Edge Cases

- **Target Face Covered**: `wa_10_ring_full` (reusing Spec `001` & Spec `002`).
- **Line-Cutter Rule Handling**: Combines target homography uncertainty $\sigma_{\text{hom}}$ (`TargetGeometryReport.homography_uncertainty_norm`) with arrow tip localization uncertainty $\sigma_{\text{tip}}$ in quadrature: $\sigma_{\text{pos}} = \sqrt{\sigma_{\text{hom}}^2 + \sigma_{\text{tip}}^2}$.
- **Entry-Point vs. Shaft/Shadow Distinction**: Must distinguish dark arrow shafts, bright orange nocks + white fletching vanes, cast shaft shadows, and circular target-face punctures.
- **Real-World Stress Conditions Addressed**:
  - [x] Heavily punctured / torn target faces (especially gold `10`/`X` wear)
  - [x] Harsh outdoor shadows & arrow shaft shadows
  - [x] Perspective skew, wavy/wrinkled face, and edge curling
  - [x] Partially cropped outer white rings (`1`/`2`)
  - [x] Tight arrow groupings & overlapping shafts/fletchings

---

## 4. Abstention (`?`) & Precision Requirements

- **Precision Mandate**: Non-`?` precision gate remains **≥ 99.0%**.
- **Required `?` Triggers**:
  - `ambiguous_line_cutter`: $\sigma_{\text{pos}}$ straddles a ring boundary.
  - `occluded_entry_point`: Crossing shaft/fletching occludes a candidate tip or two endpoints collide within occlusion radius.
  - `low_detection_confidence`: Missing/ambiguous tip polarity cues or weak ridge contrast (`< min_confidence`).
  - `severe_target_distortion`: Propagated from `TargetGeometryReport.severe_target_distortion`.
  - `missing_expected_arrow`: Fewer than `--expected-arrows N` physical arrows detected.

---

## 5. I/O & Debug Overlay Contracts

- **Library API (`archery-core`)**:
  - `arrow_detect::ArrowDetector` trait, `ClassicalArrowDetector`, `ArrowDetectConfig`, `DetectedArrow`, `ArrowDetectionOutput`
  - `pipeline::score_image(...)` & `pipeline::score_batch(...)` returning `ScoringResult` + debug geometry/arrow metadata
  - `overlay::render_scored_debug_overlay(...)`
- **CLI (`archery-image-scorer`)**:
  - `score`: End-to-end single-image or batch scoring (`--format text|json`, `--debug-image`, `--expected-arrows`, `--shaft-diameter-mm`).
  - `eval-dataset`: End-to-end evaluation against a ground-truth manifest (`--split`, `--expected-arrows-from-manifest`, `--debug-dir`, `--min-precision`).

---

## 6. Cross-Platform CPU Determinism Requirements

- 100% pure Rust, offline, CPU-only, zero Python runtime, zero network calls.
- Fixed deterministic ordering of detected ridges/segments and canonical `ArrowResult` sorting guarantee **byte-identical JSON** across repeated runs on macOS, Linux, and Windows.

---

## 7. Out of Scope

- Multi-angle geometric fusion across multiple photos of the same target end (`--multi-angle` — Spec `004`).
- Local ONNX Runtime (`ort` CPU EP) neural arrow/entry-point model + offline Python `training/` pipeline (follow-up spec once Spec `003` establishes the trait boundary and classical CV baseline metrics on `test_data/`).
- Indoor 3-spot / Vegas target faces.

---

## 8. `[NEEDS CLARIFICATION]` Tracker

- **Resolved Architectural Decision**: Spec `003` introduces the extensible `ArrowDetector` trait and delivers the pure-Rust classical CV detector + full end-to-end scoring/eval/overlay pipeline first (zero native ONNX binaries or unlabeled weights yet), leaving `ort` (CPU EP) integration for a follow-up ML spec to lower abstention rate on tight clusters, weathered rings, and low-contrast Black-ring entries while keeping the ≥ 99.0% non-`?` precision bar.
