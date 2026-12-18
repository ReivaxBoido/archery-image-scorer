# Implementation Plan: Arrow Detection, Scoring Pipeline & Annotated Overlays

| Field | Value |
| :--- | :--- |
| **Spec ID** | `003-arrow-detection-and-scoring` |
| **Spec Link** | [`spec.md`](./spec.md) |
| **Status** | `Completed` |
| **Constitution Version** | `1.0.0` |
| **Author** | Maintainer + AI Architect |
| **Updated** | `2026-12-18` |

---

## 1. Constitution Compliance Check (Mandatory Gate)

Verify every item against [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md):

- [x] **Precision-First (Art. I.1–I.2)**: Ambiguous tip polarity, crossing-shaft occlusions, severe target distortion, and boundary-straddling uncertainty emit `?` rather than guessing. Never lower confidence thresholds on `test_data/` to artificially suppress `?`.
- [x] **Library-First Offline Core (Art. I.3, IV.1)**: `ArrowDetector`, `ClassicalArrowDetector`, `pipeline::score_image`, and `overlay::render_scored_debug_overlay` live in `archery-core`; `archery-cli` remains a thin wrapper.
- [x] **Strictly CPU-Only & Deterministic (Art. IV.4)**: Pure CPU Rust code with canonical ridge/arrow sorting and zero non-deterministic hash maps (`BTreeMap`/`Vec` sorting only).
- [x] **No Unapproved Native C++ CV Bindings (Art. IV.2)**: Uses pure-Rust `image` + `nalgebra` already in workspace — zero OpenCV or native C++ libraries.
- [x] **Zero Production `.unwrap()` / `.expect()` (Art. IV.1)**: Enforced by workspace `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]`.
- [x] **Golden Dataset Split Hygiene (Art. V.1)**: All detector heuristics and tuning occur strictly against synthetic tests and `dev_validation` (7 photos); `eval_holdout` (6 photos) is run once at completion without tuning on it. Raw `.jpg` files in `test_data/` are untouched.
- [x] **AGPL-3.0 Dependency Audit (Art. VII.2)**: Zero new third-party dependencies added in Spec `003`.
- [x] **Open `[NEEDS CLARIFICATION]` Items**: Architectural choice (classical CV behind `ArrowDetector` trait first; `ort` ONNX ML deferred) noted explicitly for user sign-off before coding.

---

## 2. Architecture & Module Design

### 2.1 Affected Crates & Modules
- `crates/archery-core/src/`:
  - `arrow_detect.rs` *(new)*:
    - `ArrowDetectConfig` (tunable, versioned configuration struct with conservative defaults).
    - `DetectedArrow` (segment endpoints `[u0, v0] -> [u1, v1]` in canonical rectified `1024×1024` pixels, `entry_xy_norm: [f64; 2]`, `nock_xy_norm: Option<[f64; 2]>`, `tip_uncertainty_norm: f64`, `confidence: f64`, `abstain_reason: Option<AbstainReason>`).
    - `ArrowDetector` trait (`detect_arrows(&self, rectified: &RgbImage, geometry: &TargetGeometryReport, config: &ArrowDetectConfig) -> Result<Vec<DetectedArrow>, ScorerError>`).
    - `ClassicalArrowDetector`: Pure-Rust shaft & entry-point localizer (detailed in Section 2.2).
  - `pipeline.rs` *(new)*:
    - `ScoredImageArtifacts` (`result: ScoringResult`, `geometry: TargetGeometryReport`, `detected_arrows: Vec<DetectedArrow>`, `rectified: RgbImage`).
    - `score_image(...)` & `score_batch(...)`: Runs `detect_target_geometry` → `rectify_image` → `detector.detect_arrows` → maps detections into `EntryPointObservation`s with $\sigma_{\text{pos}} = \sqrt{\sigma_{\text{hom}}^2 + \sigma_{\text{tip}}^2}$ (and propagates `SevereTargetDistortion` if flagged) → `score_observations`.
  - `overlay.rs` *(extended)*:
    - `render_scored_debug_overlay(artifacts: &ScoredImageArtifacts, face: &TargetFaceSpec) -> RgbImage`: Renders rectified target + WA rings + shaft line segments + shaft-radius entry reticles + crisp pure-Rust `5×7` bitmap font labels (`#id:score`, highlighting `?` arrows in high-contrast amber/red).
  - `lib.rs`: Export new modules and public types.
- `crates/archery-cli/src/`:
  - `cli.rs`: Wire `score` (`--format`, `--debug-image`, `--expected-arrows`, `--shaft-diameter-mm`, `--multi-angle`) and add `eval-dataset` subcommand (`--manifest`, `--split`, `--expected-arrows-from-manifest`, `--debug-dir`, `--min-precision`, `--format`).
  - `format.rs`: Ensure `format_scoring_text` highlights `candidate_scores`, `abstain_reason`, and `min–max` totals cleanly.
  - `main.rs`: Execute `score` and `eval-dataset` with deterministic exit codes (`0`, `1`, `2`, `3`).

### 2.2 Classical CV Arrow & Entry-Point Localization (`ClassicalArrowDetector`)

Because Spec `002` already rectifies the target face onto a canonical `1024×1024` plane (`center = (512, 512)`, `ring 1 = 460 px`), ring geometry and color bands are known analytically at every pixel! This unlocks a powerful **Circular-Arc Median Background Subtraction** pipeline:

1. **Circular-Arc Median Background Subtraction (`1024×1024`)**:
   - Every target-face ring, color transition, printed dividing hairline, and printed ring number (`10`, `9`, `8`...) is nearly constant along a circle of radius $r$ from `(512, 512)` (except at small local text/holes).
   - For each interior pixel $(x, y)$ at radius $r = \text{hypot}(x - 512, y - 512)$ and angle $\theta$:
     - Sample `K = 15` points along the circular arc at the same radius $r$ over angles $\theta \pm [3^\circ .. 21^\circ]$ and compute the per-channel median RGB `(mr, mg, mb)`.
     - Compute luminance/chromatic residual:
       - `dark_res = max(0, (mr + mg + mb)/3 - (r + g + b)/3)` (isolates dark arrow shafts, cast shadows, and dark punctures regardless of whether the shaft crosses Gold, Red, Blue, Black, or White!).
       - `nock_score`: bright orange/red-orange tail marker (`R > 160 && R > B + 60 && G in [40..175]`).
       - `vane_score`: bright white/light-gray fletching contrast relative to local arc median.
   - *(Note: On the Black ring `0.60 < r <= 0.80`, shafts are dark-on-dark, so shaft segments split into inner and outer halves across Black—handled cleanly by Step 3 below!)*
2. **Elongated Ridge Extraction & PCA Line Fitting**:
   - Threshold `dark_res` with hysteresis (high seed threshold + lower connected continuation threshold) to obtain foreground dark components.
   - Reject small circular punctures (`area < min_shaft_area` or `major_axis / minor_axis < 2.8` or length `< 18 px`).
   - Fit PCA primary axis and endpoints `(p_a, p_b)` + perpendicular width (`<= 14 px` to reject wide shadows/target straps) to each elongated ridge.
3. **Collinear Merging Across Black Rings / Occlusions**:
   - Sort segments deterministically by length descending, then coordinates.
   - Merge collinear segments whose line angles agree within `8°`, lateral perpendicular offset `<= 10 px`, and axial gap is bridged across a Black ring or small crossing overlap.
4. **Shadow Rejection (Shaft vs. Cast Shadow Vertex Analysis)**:
   - Outdoor photos show a characteristic **"V" or narrow-angle pair** meeting at the entry point on the target face: one arm is the physical shaft (terminating in orange nock + white vanes away from the entry tip, crisp edges, radial-inward/outward perspective toward camera), while the other arm is the **cast shadow** (softer gradient, uniform darkened tint of the underlying ring color rather than opaque black/carbon, NO nock/vanes at either end, and consistent parallel sun-shadow direction across the whole image!).
   - Compute per-segment **nock/vane tail evidence** and **shadow-likeness score** (preservation of underlying ring hue/chroma ratio vs. true opaque shaft + matching dominant shadow azimuth).
   - Reject segments classified with high certainty as cast shadows (`no nock/vane evidence + shadow chroma preservation + shares vertex with a confirmed physical shaft`).
   - If a segment has **ambiguous** shadow vs. shaft evidence (or ambiguous tip vs. nock polarity), **DO NOT GUESS**: emit `DetectedArrow` with `abstain_reason: Some(AbstainReason::LowDetectionConfidence)` or `OccludedEntryPoint`!
5. **Entry-Point Polarity & Uncertainty Estimation**:
   - For each physical shaft segment `[p_a, p_b]`:
     - Score tail cues (orange nock + white vanes) around `p_a` vs. `p_b` (within a `28 px` cone extending outward past the endpoint).
     - The endpoint opposite the nock/vanes is the **entry point**!
     - If one endpoint sits near/outside the outer frame or both endpoints have conflicting/zero nock cues, abstain (`LowDetectionConfidence`) unless geometry unambiguously proves entry direction; when uncertain, always emit `?`!
     - Check whether another shaft segment passes within `12 px` of the candidate entry point (`OccludedEntryPoint`).
     - Compute normalized entry coordinates `[(u - 512) / 460, (v - 512) / 460]` and conservative `tip_uncertainty_norm` (`>= 0.005` baseline + extra uncertainty for steep grazing angles or low local contrast).

### 2.3 Architecture Decision Records (ADRs)
- **ADR-003 (Trait-Abstracted Classical CV Baseline in Spec `003`; ONNX `ort` Deferred)**: Implementing `ArrowDetector` as a clean trait in `archery-core` with `ClassicalArrowDetector` first delivers an immediate offline, dependency-free, CPU-deterministic end-to-end scorer and quantitative baseline on `test_data/`. Any edge cases where classical CV consistently abstains (`?`) become exact, data-driven requirements for a future `ort` CPU-EP ML detector spec (`Spec 005`).

---

## 3. Dependency & AGPL-3.0 License Audit

No new crates added in Spec `003` (reuses workspace `image`, `nalgebra`, `rand`, `rand_chacha`, `serde`, `serde_json`, `thiserror`, `clap`).

---

## 4. TDD & Golden-Dataset Evaluation Plan

1. **Synthetic Arrow-on-Target Stress Suite (`crates/archery-core/tests/`)**:
   - Extend synthetic target renderer to draw angled shafts with dark carbon body, orange nocks, white vanes, and cast shadows at exact known `(x, y)` entry points:
     - Clean angled arrows across `X`, `10`..`1`, `M` (verifying entry point error `< 0.012` normalized and exact ring calls, NOT nock coordinates!).
     - Cast shadow V-pairs (verifying shadow is ignored and not double-counted).
     - Line-cutter arrow + uncertainty triggering `X` promotion vs. `ambiguous_line_cutter` (`?`).
     - Overlapping/crossing shafts near an entry point triggering `occluded_entry_point` (`?`).
     - Byte-identical JSON determinism across repeated `score_image` runs.
2. **CLI Contract Tests (`crates/archery-cli/tests/cli_contracts.rs`)**:
   - `score` on synthetic target PNG with known arrows outputs valid `schema_version = "1.0.0"` JSON, writes `--debug-image` PNG, handles `--expected-arrows N`, and returns `exit 3` for `--multi-angle`.
   - `eval-dataset` runs end-to-end on a temp manifest + synthetic PNGs, outputting `EvalReport` JSON and enforcing `--min-precision`.
3. **Real Outdoor Evaluation (`test_data/ground_truth.json`)**:
   - Phase A (`dev_validation` — 7 images): Tune `ClassicalArrowDetector` parameters strictly on `dev_validation` + synthetic tests while inspecting rendered `--debug-dir` PNG overlays visually via `read_file`. Target **≥ 99.0% non-`?` precision**.
   - Phase B (`eval_holdout` — 6 images): Run ONE non-tuned evaluation pass on `eval_holdout` via `eval-dataset --split eval_holdout` and visually inspect overlays.

---

## 5. Debug Overlay Verification Plan

- Generate scored debug PNGs for all `dev_validation` photos (`--debug-dir scratch/spec003_dev/`) and inspect via `read_file` to confirm:
  1. Entry-point reticles sit at the target-face penetration point (not nocks/fletchings/shadows);
  2. Cast shadows are NOT annotated as arrows;
  3. Any uncertain detections are clearly highlighted as `?` with readable labels.

---

## 6. Risks & Re-Plan Triggers

- **Known Risks**:
  - Arrows embedded entirely inside the dark Black ring (`0.60..0.80`) or severely overlapped tight groupings (e.g., `photo_4` 9/8 cluster) may lack full-contrast shafts; precision-first design requires abstaining (`?`) or catching missing arrows via `--expected-arrows` rather than guessing.
  - Bright outdoor sunlight vs. shadow boundaries can create false edge gradients unless circular-arc median subtraction operates cleanly on local radial slices.
- **Re-Plan Triggers**:
  - Non-`?` precision on `dev_validation` drops below `99.0%` (i.e., even a single false-confident mis-scored arrow that isn't caught by abstention) — must tighten abstention / polarity checks before proceeding.
