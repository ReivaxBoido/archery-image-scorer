# Feature Specification: Workspace, Core Scoring Engine, and Golden Dataset Harness

| Field | Value |
| :--- | :--- |
| **Spec ID** | `001-workspace-and-golden-dataset` |
| **Branch** | `001-workspace-and-golden-dataset` |
| **Status** | `Implemented` |
| **Constitution Version** | `1.0.0` |
| **Created** | `2026-12-18` |
| **Updated** | `2026-12-18` |

---

## 1. Summary & Goal

Establish the foundational **Rust Cargo workspace** (`archery-core` library crate + `archery-cli` binary `archery-image-scorer`), data-driven **World Archery 10-ring full target face** model (`wa_10_ring_full`), analytical **line-cutter and precision-first `?` abstention scoring engine**, versioned **JSON & CLI output contracts**, and the **golden-dataset manifest validator & evaluation harness** supporting `test_data/ground_truth.json`.

Spec `001` builds and verifies the entire domain scoring engine, CLI surface, and evaluation infrastructure first so that subsequent computer-vision and ONNX inference specs (`002`–`004`) plug directly into a tested, deterministic, Constitution-compliant foundation.

---

## 2. User Scenarios & Acceptance Criteria

### Scenario 1: Confirmed Ring Scoring & Deterministic Summary
- **Given**: A `wa_10_ring_full` target face (`122.0 cm` outer ring-1 diameter) and a list of high-confidence target-plane arrow entry points well inside distinct rings (including `X`, `10`–`1`, and `M` outside ring 1).
- **When**: The scoring engine scores the observations.
- **Then**:
  - Each arrow receives its exact score label (`"X"`, `"10"`..`"1"`, or `"M"`), `points` (`10` for `X` and `10`, `0` for `M`), `is_x` (`true` only for `"X"`), `abstain_reason: null`, and normalized `target_plane_xy`.
  - Output arrows are ordered deterministically (descending score value with `X` before `10`, then ascending radial distance, then canonical `(x, y)` tie-break).
  - `summary` computes exact `detected_count`, `confirmed_count`, `uncertain_count = 0`, `confirmed_total`, `min_possible_total == confirmed_total`, `max_possible_total == confirmed_total`, `x_count`, and `ten_count` (`X` + `10`).

### Scenario 2: World Archery Line-Cutter Inner-Circle Promotion
- **Given**: A target face with physical diameter `122.0 cm` and default arrow shaft outer diameter `5.5 mm` (or a valid `--shaft-diameter-mm` override in `(0.0, 9.3]`), plus an arrow entry point whose center lies in an outer ring (e.g., `9` or `10`) but whose shaft outer radius touches or breaks the outer edge of the inner dividing line (e.g., `10`/`9` or `X`/`10` line) cleanly beyond positional uncertainty $\sigma_{\text{pos}}$.
- **When**: The line-cutter evaluator computes the radial contact interval.
- **Then**: The arrow is promoted to the **inner (higher-value)** ring (`"10"` or `"X"`), with `abstain_reason: null`.

### Scenario 3: Precision-First Abstention (`?`) & Candidate Bounds
- **Given**: An observation where ANY of the following holds:
  1. Positional uncertainty $\sigma_{\text{pos}}$ causes the inner-edge band $[r_{\text{entry}} - r_{\text{shaft}} - \sigma_{\text{pos}},\, r_{\text{entry}} - r_{\text{shaft}} + \sigma_{\text{pos}}]$ to straddle a ring boundary $R_k$;
  2. Detection confidence is below the configured abstention threshold;
  3. An explicit upstream uncertainty condition is flagged (`occluded_entry_point`, `severe_target_distortion`, or `multi_angle_conflict`).
- **When**: The scoring engine evaluates the observation.
- **Then**:
  - The arrow is scored as `"?"`, `points: null`, `is_x: false`, and `abstain_reason` is set to the corresponding controlled enum string.
  - For `ambiguous_line_cutter`, `candidate_scores` lists the plausible rings in descending order (e.g., `["10", "9"]` or `["X", "10"]`), and `summary.min_possible_total` / `summary.max_possible_total` tighten to the minimum and maximum point values of `candidate_scores` (note: `["X", "10"]` yields `10..10` points while `score` remains `"?"` because `is_x` is uncertain).

### Scenario 4: `--expected-arrows N` Handling
- **Given**: `--expected-arrows N` is specified alongside $M$ physical detections.
- **When**:
  - Case A ($M < N$): Fewer arrows are detected than expected.
  - Case B ($M > N$): More arrows are detected than expected.
- **Then**:
  - In Case A, $N - M$ synthetic `"?"` arrow records are appended with `abstain_reason = "missing_expected_arrow"`, `target_plane_xy: null`, `confidence: 0.0`, `candidate_scores: null`, contributing `+0` to `min_possible_total` and `+10` to `max_possible_total` per missing arrow. `summary.detected_count == M`, `summary.uncertain_count` includes the $N - M$ missing entries, and a diagnostic warning is recorded.
  - In Case B, all $M$ detections are preserved (never silently dropped) and `warnings` includes a count-mismatch diagnostic.

### Scenario 5: Golden-Dataset Manifest Validation & Evaluation Harness
- **Given**: A ground-truth manifest conforming to `test_data/ground_truth.json` (`schema_version = "1.0.0"`) and a set of predicted `ScoringResult`s.
- **When**: `archery-image-scorer validate-manifest <path>` or `archery-image-scorer eval --manifest <path> --predictions <path>` is invoked.
- **Then**:
  - `validate-manifest` verifies JSON schema validity, `arrow_count == scores.len()`, exact `total` / `x_count` / `ten_count` arithmetic, and existence of all referenced image files relative to the manifest directory.
  - `eval` computes per-split (`dev_validation`, `eval_holdout`, and overall) metrics: non-`?` precision (verified against the `≥ 99.0%` gate), `?` abstention rate, total error MAE on confirmed ends, per-`abstain_reason` counts, and determinism verification.

### Scenario 6: CLI Stream Discipline & Exit Codes
- **Given**: Invocations of `archery-image-scorer` with valid or invalid inputs.
- **When**: Commands run with `--format text` (default) or `--format json`.
- **Then**:
  - `stdout` contains ONLY the clean human-readable summary or valid JSON (no logs or banners).
  - `stderr` receives warnings, progress notes, and error diagnostics.
  - Exit codes are deterministic:
    - `0`: Successful command execution (including valid scoring results containing `?` arrows, and passing `validate-manifest` / `eval`).
    - `1`: Unexpected internal error.
    - `2`: Invalid CLI arguments, invalid `--shaft-diameter-mm` (`<= 0.0` or `> 9.3`), missing/unreadable files, or malformed manifest/JSON.
    - `3`: Scoring pipeline target/arrow vision stages requested on raw images via `score` before Spec `002`/`003` CV stages are implemented (explicitly fails cleanly with a clear error rather than guessing or emitting fake scores) or future unrecoverable target-detection failure.

---

## 3. Archery Domain & Real-World Edge Cases

- **Target Face Covered**: `wa_10_ring_full` (default diameter `122.0 cm`, configurable for `80.0 cm`, `60.0 cm`, `40.0 cm` full faces).
  - Canonical normalized ring outer radii relative to ring `1` (`1.00`):
    - `X`: `0.05`
    - `10`: `0.10`
    - `9`: `0.20`
    - `8`: `0.30`
    - `7`: `0.40`
    - `6`: `0.50`
    - `5`: `0.60`
    - `4`: `0.70`
    - `3`: `0.80`
    - `2`: `0.90`
    - `1`: `1.00`
    - `M`: `r > 1.00`
  - **Dividing-Line Stroke Width**: Target face specs model printed dividing lines explicitly (configurable normalized/mm half-width; World Archery rules award the inner ring when the shaft touches the outer edge of the dividing line).
  - **Extensibility**: `TargetFaceSpec` stores ring definitions as data (`Vec<RingZone>`), enabling future indoor 40 cm / 3-spot faces (`10`..`6` + `M`) without rewriting scoring logic.
- **Arrow Shaft Diameter**: Default `5.5 mm` (`r_shaft = 2.75 mm`), configurable via `--shaft-diameter-mm <f64>`, validated strictly in `(0.0, 9.3]` mm (World Archery rule maximum shaft diameter).
- **Real-World Stress Conditions Addressed in Spec `001`**:
  - [x] **Manifest & evaluation metadata** captures real-world conditions observed in `test_data/` (`dev_validation` vs `eval_holdout`, `practice` 7-arrow end, tight overlapping shafts, cropped outer rings).
  - [x] **Scoring engine** handles arbitrary localization uncertainty $\sigma_{\text{pos}}$ passed from future CV/ONNX stages, ensuring heavily distorted/occluded faces safely trigger `?` instead of false-confident calls.
  - [ ] *Image pixel processing under wear/shadows/skew/cropping*: Deferred to Spec `002` and Spec `003`.

---

## 4. Abstention (`?`) & Precision Requirements

- **Precision Mandate**: Non-`?` precision gate remains **≥ 99.0%**.
- **Controlled `abstain_reason` Enum Values**:
  - `ambiguous_line_cutter`: Uncertainty interval $[r_{\text{entry}} - r_{\text{shaft}} - \sigma_{\text{pos}},\, r_{\text{entry}} - r_{\text{shaft}} + \sigma_{\text{pos}}]$ straddles one or more ring boundaries $R_k$.
  - `occluded_entry_point`: Upstream observation indicates entry point cannot be directly observed.
  - `low_detection_confidence`: Observation confidence `< config.min_confidence` (never lowered to suppress `?`).
  - `severe_target_distortion`: Target homography/rectification residual exceeds threshold.
  - `multi_angle_conflict`: Multiple views disagree beyond tolerance (used in Spec `004`).
  - `missing_expected_arrow`: Fewer than `--expected-arrows N` physical detections confirmed.
- **Exact Boundary Tie Behavior**: If $\sigma_{\text{pos}} == 0$ (idealized synthetic test) and $r_{\text{entry}} - r_{\text{shaft}} \le R_k$ exactly, World Archery inner-circle promotion applies; if $\sigma_{\text{pos}} > 0$ and the interval straddles $R_k$, `ambiguous_line_cutter` triggers.

---

## 5. I/O & Debug Overlay Contracts

- **CLI Binary Name**: `archery-image-scorer`
- **Subcommands**:
  - `archery-image-scorer score <IMAGE>... [--multi-angle] [--expected-arrows <N>] [--shaft-diameter-mm <MM>] [--target-face <FACE>] [--target-diameter-cm <CM>] [--format text|json] [--debug-image <PATH>]`
    *(In Spec `001`, validates all arguments and inputs and exits with code `3` stating CV target/arrow detection is scheduled for Specs `002`–`003`, preventing silent stub outputs.)*
  - `archery-image-scorer validate-manifest <MANIFEST_PATH> [--format text|json]`
  - `archery-image-scorer eval --manifest <MANIFEST_PATH> --predictions <PREDICTIONS_JSON> [--min-precision <0.99>] [--format text|json]`
- **JSON Output Contract (`schema_version = "1.0.0"`)**:
  - Matches Constitution Article III.2 (`schema_version`, `mode`, `target_face`, `source_images`, `expected_arrows`, `arrows[]`, `summary`, `warnings[]`).
- **Annotated Debug Image Overlay**:
  - Spec `001` defines the `DebugOverlayRequest` / output path validation in CLI & library interfaces; pixel-level rendering on rectified images is implemented in Specs `002`–`003`.

---

## 6. Cross-Platform CPU Determinism Requirements

- Pure Rust implementation with zero network calls, zero telemetry, and zero Python runtime dependency.
- Strictly CPU-only execution across macOS, Linux, and Windows.
- Canonical sorting of `arrows`, `candidate_scores`, and `warnings` plus deterministic float formatting ensure **byte-identical JSON** across repeated runs.

---

## 7. Out of Scope

- Classical CV target-face detection, ellipse fitting, and perspective homography rectification (Spec `002`).
- ONNX Runtime (`ort`) arrow shaft/entry-point detection and annotated debug image pixel rendering (Spec `003`).
- Multi-angle geometric fusion across multiple photos of the same end (Spec `004`).
- Indoor 3-spot / Vegas / NFAA target face presets (future spec; only the data-driven `TargetFaceSpec` abstraction is built here).

---

## 8. `[NEEDS CLARIFICATION]` Tracker

- None — all scope, toolchain, CLI binary name (`archery-image-scorer`), default shaft diameter (`5.5 mm`, max `9.3 mm`), and manifest location (`test_data/ground_truth.json`) decisions were resolved with the maintainer on `2026-12-18`.
