# Feature Specification: World Archery Target Geometry & Homography Rectification

| Field | Value |
| :--- | :--- |
| **Spec ID** | `002-wa-target-geometry-and-rectification` |
| **Branch** | `002-wa-target-geometry-and-rectification` |
| **Status** | `Implemented` |
| **Constitution Version** | `1.0.0` |
| **Created** | `2026-12-18` |
| **Updated** | `2026-12-18` |

---

## 1. Summary & Goal

Implement **pure-Rust, offline, CPU-only, deterministic** classical computer vision target-face localization, concentric color-boundary extraction, projective homography rectification (`target_plane <-> image_px`), geometric uncertainty estimation (`homography_uncertainty_norm` and `severe_target_distortion`), and annotated concentric-ring debug overlays (`--debug-image` and `--rectified-image`) for World Archery 10-ring full target faces (`wa_10_ring_full`).

This stage establishes the exact coordinate transformation between raw camera pixels and the normalized canonical 2D target plane ($r = 1.00$ at outer ring `1`, $(0, 0)$ at target center) required before Spec `003` localizes arrow entry points and evaluates line-cutters.

---

## 2. User Scenarios & Acceptance Criteria

### Scenario 1: Perspective-Skewed Target Geometry Recovery & Rectification
- **Given**: A synthetic or real photo of a `wa_10_ring_full` target face captured under moderate-to-strong perspective skew (e.g., camera tilted horizontally/vertically).
- **When**: `inspect_target_geometry` (or `archery-image-scorer inspect-target <IMAGE>`) runs on the image.
- **Then**:
  - The detector locates the concentric target face, fits a projective homography `H` (`target_plane_xy -> image_xy`), and computes its inverse `H_inv` (`image_xy -> target_plane_xy`).
  - Radial boundary inlier RMSE on normalized target coordinates is `<= 0.015` (≤ 15% of one ring width).
  - If `--rectified-image <PATH>` is requested, a `1024×1024` rectified canonical PNG is generated where target center `(0, 0)` sits at `(512, 512)` and outer ring `1` (`r = 1.00`) maps to radius `460 px`.

### Scenario 2: Partially Cropped Outer White Rings
- **Given**: An image where outer white rings `1` and/or `2` (or outer target corners) extend outside the camera frame (as observed in `photo_1`, `photo_3`, `photo_5`, `photo_12`, `photo_13`).
- **When**: The detector extracts color-boundary transitions (`Gold↔Red @ 0.20`, `Red↔Blue @ 0.40`, `Blue↔Black @ 0.60`, `Black↔White @ 0.80`).
- **Then**:
  - Pixels within an explicit frame-border exclusion margin are never treated as true color boundaries.
  - Full target geometry is still accurately recovered from the visible inner concentric boundaries (`0.20`–`0.80`), with a diagnostic warning noting cropped outer boundaries.

### Scenario 3: Heavily Punctured Gold, Outdoor Shadows & Embedded Arrow Shafts
- **Given**: Real outdoor photos containing hundreds of prior holes in the gold `10`/`X` patch, tree/frame/shaft shadows, and embedded dark arrow shafts crossing multiple rings, as well as background clutter (e.g., blue barrels/buildings/sky).
- **When**: Target localization and boundary fitting run.
- **Then**:
  - Spatial connected-component consistency around the Gold/Red core rejects background objects (such as blue barrels or sky) from being mistaken for target rings.
  - Fixed-seed RANSAC + Huber-weighted nonlinear refinement reject arrow shafts, shadows, and punctures as outliers without pulling the fitted rings off-center.

### Scenario 4: Precision-First Failure & Distortion Flagging ("Never Guess")
- **Given**: Either (a) an image with no valid WA target face or insufficient angular boundary coverage, or (b) a severely warped/wrinkled/non-planar target face whose residual exceeds calibrated limits (`inlier_p95_norm > 0.025`).
- **When**: Target detection runs.
- **Then**:
  - Case (a): Fails cleanly with `ScorerError::TargetDetectionFailed` (CLI exit `3`), never fabricating a homography.
  - Case (b): Marks `severe_target_distortion = true`, elevates `homography_uncertainty_norm` conservatively, and emits a diagnostic warning so downstream scoring (`Spec 003`) abstains (`?` with `severe_target_distortion`) instead of guessing ring calls.

### Scenario 5: Annotated Ring Debug Overlay & CLI Inspection
- **Given**: `archery-image-scorer inspect-target <IMAGE> [--debug-image <PATH>] [--rectified-image <PATH>] [--target-diameter-cm 122] [--format text|json]`.
- **When**: The command executes.
- **Then**:
  - `stdout` emits either a clean human-readable geometry report or deterministic JSON containing `homography_target_to_image`, `inlier_rmse_norm`, `inlier_p95_norm`, `homography_uncertainty_norm`, `angular_coverage`, `severe_target_distortion`, `detected_boundaries`, and `warnings`.
  - `--debug-image` renders high-contrast concentric rings (`X`, `10`..`1`) and a center crosshair reprojected onto the original image.
  - `--rectified-image` renders the `1024×1024` rectified target face (optionally overlaid with canonical rings for visual verification).

### Scenario 6: CPU-Only Byte-Identical Determinism
- **Given**: Identical input image and configuration run twice on CPU.
- **When**: `inspect-target --format json` executes twice.
- **Then**: Outputs are **byte-identical** (governed by fixed deterministic `ChaCha8Rng` seed and canonical ordering).

---

## 3. Archery Domain & Real-World Edge Cases

- **Target Face Covered**: `wa_10_ring_full` (default `122.0 cm`, configurable for `80.0`, `60.0`, `40.0 cm`).
- **Canonical Color-Zone Boundaries Used for Rectification**:
  - `Gold ↔ Red`: $r = 0.20$
  - `Red ↔ Blue`: $r = 0.40$
  - `Blue ↔ Black`: $r = 0.60$
  - `Black ↔ White`: $r = 0.80$
  - *(Printed inner black hairline circles `X=0.05`, `10=0.10`, `7=0.30`..`1=1.00` are reprojected from the solved homography and visually verified via `--debug-image`.)*
- **Real-World Stress Conditions Addressed**:
  - [x] Heavily punctured / torn target faces (especially gold `10`/`X` wear)
  - [x] Harsh outdoor shadows & arrow shaft shadows
  - [x] Perspective skew, wavy/wrinkled face, and edge curling
  - [x] Partially cropped outer white rings (`1`/`2`)
  - [x] Tight arrow groupings & overlapping shafts/fletchings crossing rings

---

## 4. Abstention (`?`) & Precision Requirements

- **Precision Mandate**: Target geometry errors directly propagate to line-cutter errors, so Spec `002` MUST NOT guess a homography when fit quality is poor:
  - Minimum inlier boundary count and angular coverage thresholds must pass, otherwise `ScorerError::TargetDetectionFailed` (`exit 3`).
  - `homography_uncertainty_norm` MUST conservatively reflect measured boundary fit residuals (`inlier_p95_norm` + margin), never artificially shrunk.
  - `severe_target_distortion = true` when `inlier_p95_norm > 0.025` or angular coverage is degraded beyond threshold.

---

## 5. I/O & Debug Overlay Contracts

- **Library API (`archery-core`)**:
  - `geometry::Homography` (`target_to_image`, `image_to_target`, `rectify_image`)
  - `target_detect::detect_target_geometry(image, face, config) -> Result<TargetGeometryReport, ScorerError>`
  - `overlay::render_target_debug_overlay(...)` & `overlay::render_rectified_target(...)`
- **CLI Subcommand (`archery-image-scorer`)**:
  - `inspect-target <IMAGE> [--target-diameter-cm <CM>] [--debug-image <PATH>] [--rectified-image <PATH>] [--format text|json]`
  - Existing `score` command remains exit `3` (awaiting Spec `003` arrow detection) unless `--target-diameter-cm` or image path is invalid (`exit 2`).

---

## 6. Cross-Platform CPU Determinism Requirements

- 100% pure Rust (`image`, `nalgebra`, `rand`, `rand_chacha`), zero native OpenCV, zero network calls, zero Python.
- Fixed deterministic `ChaCha8Rng` seed (`0xA8C4_E810_0002`) for RANSAC sampling.
- Identical JSON output across repeated runs on macOS, Linux, and Windows.

---

## 7. Out of Scope

- Arrow shaft/entry-point detection and ONNX Runtime (`ort`) inference (Spec `003`).
- Automated end scoring on raw images via `score` (Spec `003`).
- Multi-angle geometric fusion across multiple images (Spec `004`).
- Indoor 3-spot / Vegas target faces (future spec).

---

## 8. `[NEEDS CLARIFICATION]` Tracker

- None — all geometry interfaces, pure-Rust CV mandate, and split hygiene rules follow Constitution `v1.0.0`.
