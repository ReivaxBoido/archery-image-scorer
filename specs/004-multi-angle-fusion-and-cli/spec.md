# Feature Specification: Multi-Angle End Fusion & CLI Polish

| Field | Value |
| :--- | :--- |
| **Spec ID** | `004-multi-angle-fusion-and-cli` |
| **Branch** | `004-multi-angle-fusion-and-cli` |
| **Status** | `Implemented` |
| **Constitution Version** | `1.0.0` |
| **Created** | `2026-12-18` |
| **Updated** | `2026-12-18` |

---

## 1. Summary & Goal

Implement **Multi-Angle End Fusion** (`--multi-angle`) in `archery-core` and `archery-cli`, combining observations from two or more photographs of the same archery target end taken from distinct camera angles onto the shared canonical `wa_10_ring_full` target plane. Cross-view clustering, inverse-variance positional fusion, and 2D shaft-ray triangulation resolve single-view occlusions and tighten borderline line-cutter uncertainty while strictly enforcing Constitution precision invariants (`multi_angle_conflict` when views disagree, `≥ 99.0%` non-`?` precision). In addition, upgrade CLI ergonomics with `--debug-dir` support for batch/multi-angle runs and detailed human-readable single/batch summaries (`format_scoring_text` & `format_batch_text`).

---

## 2. User Scenarios & Acceptance Criteria

### Scenario 1: Multi-Angle Fusion & Uncertainty Tightening (`score --multi-angle`)
- **Given**: Two or more photos of the same `wa_10_ring_full` target end taken from distinct angles.
- **When**: `archery-image-scorer score --multi-angle <IMG1> <IMG2>... [--expected-arrows <N>] [--shaft-diameter-mm 5.5] [--debug-image <PATH>] [--debug-dir <DIR>] [--format text|json]` is executed.
- **Then**:
  - Fewer than 2 images exits `2` (`InsufficientMultiAngleViews`).
  - If any image cannot be rectified (`TargetDetectionFailed`), exits `3`.
  - Valid runs emit one `ScoringResult` (`schema_version = "1.0.0"`, `mode = "multi_angle"`, `source_images` listing every view in order) on `stdout` and exit `0`.
  - Tightly agreeing cross-view entry points combine with reduced radial uncertainty ($\sigma_{\text{fused}}$), turning borderline single-view line-cutters into confirmed calls when views corroborate both ring bounds and geometry.
  - Fused scores and summaries are **invariant to input view ordering**.

### Scenario 2: Single-View Occlusion Resolution & Ray Triangulation
- **Given**: Two views of the same arrow where one view's entry point is occluded (`occluded_entry_point`) or low-confidence while another view has an unobstructed view, and ≥ 2 shafts meet at a parallax angle `≥ 12°`.
- **When**: Multi-angle fusion clusters detections across views.
- **Then**:
  - Cross-view association links both entries directly or along the occluded view's shaft ray, resolving the occlusion to the unobstructed entry point (while keeping dual-occluded arrows as `?` with `occluded_entry_point`).
  - Forward 2D shaft-ray intersections matching clear entry points refine placement and uncertainty estimation.

### Scenario 3: Conflict & Missing-Support Abstention (`?`)
- **Given**: Two views that confidently disagree beyond `max_entry_disagreement_norm` or map to conflicting rings, an unmatched single-view ghost detection, or severe target distortion across views.
- **When**: Fusion evaluates the cluster.
- **Then**:
  - Conflicting clear views emit `?` with `abstain_reason = "multi_angle_conflict"` and `candidate_scores` spanning the conflicting rings so `summary.min_possible_total` and `max_possible_total` reflect the conflict range.
  - Single-view unmatched detections emit `?` with `LowDetectionConfidence` when `require_cross_view_support` is enabled.
  - All-distorted views emit `SevereTargetDistortion`; mixed clean + distorted views exclude distorted views from coordinate averaging and emit a warning.

### Scenario 4: Batch & Multi-Angle CLI Ergonomics (`--debug-dir`, `Batch Summary`)
- **Given**: Single, batch, or multi-angle invocations with `--debug-dir <DIR>` and `--format text`.
- **When**: Scoring completes.
- **Then**:
  - Batch mode saves per-image overlays in `--debug-dir`; multi-angle mode saves per-view overlays plus the composited fused overlay (`render_multi_angle_debug_overlay`).
  - Human-readable text output prints mode, source images, normalized `(x, y)` coordinates, `[abstain_reason]`, `candidates=[...]`, confirmed total, possible range, `X`/`10` counts, and a `Batch Summary` aggregate for multi-image batch runs.

---

## 3. Archery Domain & Real-World Edge Cases

- **Target Face(s) Covered**: `wa_10_ring_full` (reuses `TargetFaceSpec::rings_between` & `evaluate_point_ring_bounds`).
- **Line-Cutter Rule Handling**: Combined cross-view fused uncertainty feeds WA shaft-radius + boundary check (`score_observation_inputs`).
- **Entry-Point vs. Shaft/Shadow Distinction**: Individual view entries come from `ArrowDetector`; 3D parallax shafts converge at `z = 0` entry points in rectified plane.
- **Real-World Stress Conditions**:
  - [x] Heavily punctured / torn target faces (gold wear handled cleanly with conservative conflict abstention)
  - [x] Harsh outdoor shadows & arrow shaft shadows (single-view ghost/shadow detections rejected by `require_cross_view_support`)
  - [x] Perspective skew, wavy/wrinkled face, and edge curling (`severe_target_distortion` view exclusion)
  - [x] Partially cropped outer white rings (`1`/`2`)
  - [x] Tight arrow groupings & overlapping shafts/fletchings (`occluded_entry_point` resolution & 1-to-1 per-view cluster uniqueness)

---

## 4. Abstention (`?`) & Precision Requirements

- **Precision Mandate**: Non-`?` precision target remains **≥ 99.0%**.
- **Required `?` Triggers**:
  - `ambiguous_line_cutter`: Fused `[r - r_shaft - sigma_fused, r - r_shaft + sigma_fused]` straddles a ring boundary.
  - `occluded_entry_point`: No non-distorted clear view exists and at least one view reported `occluded_entry_point`.
  - `low_detection_confidence`: Unmatched single-view detection (with `require_cross_view_support`) or all views fail `min_confidence`.
  - `severe_target_distortion`: No non-distorted views remain in a cluster.
  - `multi_angle_conflict`: Clear cross-view spread exceeds `max_entry_disagreement_norm` OR distinct clear views map to different rings (`candidate_scores` populated via `face.rings_between`).
  - `missing_expected_arrow`: Fewer than `--expected-arrows N` fused clusters detected.
- **`--expected-arrows N` Behavior**: Individual views run with `expected_arrows: None` so per-view padding never pollutes cross-view fusion; caller's `expected_arrows` is enforced once on fused clusters.

---

## 5. I/O & Debug Overlay Contracts

- **Input Contract**: Library `score_multi_angle(...)`, `fuse_multi_angle_observations(...)`, `MultiAngleConfig`; CLI `score` adds `--debug-dir <DIR>` alongside `--multi-angle`, `--debug-image`, `--expected-arrows`, `--shaft-diameter-mm`, `--format`.
- **JSON Output Contract**: Conforms to `ScoringResult` (`schema_version = "1.0.0"`, `mode = "multi_angle"`), plus preserved `candidate_scores` on `multi_angle_conflict` `?` records.
- **Human-Readable CLI Summary**: Upgraded `format_scoring_text` (per-arrow coords, reasons, candidates) and `format_batch_text` (per-end + `Batch Summary`). Exit codes: `0` success (even with `?`), `2` invalid args/fewer than 2 views/IO/batch `--debug-image`, `3` target detection failure.
- **Annotated Debug Image Overlay**: `render_multi_angle_debug_overlay` composites non-OOB rectified regions across views, draws WA rings, draws distinct per-view shaft vectors, marks fused entry reticles + `#id:score` badges, and stamps `MA TOT ...`.

---

## 6. Cross-Platform CPU Determinism Requirements

- 100% pure Rust, offline, CPU-only, zero network calls, zero new crates.
- Clustering sorts candidate cross-view edges by geometry/coordinates rather than view indices and sums inverse-variance weights in canonical order for **view-order permutation invariance** and **byte-identical JSON**.

---

## 7. Out of Scope

- ONNX Runtime (`ort`) ML arrow detector and offline Python `training/` weights.
- Indoor 3-spot / Vegas faces.

---

## 8. `[NEEDS CLARIFICATION]` Tracker

- None.
