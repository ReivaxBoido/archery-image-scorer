# Implementation Plan: World Archery Target Geometry & Homography Rectification

| Field | Value |
| :--- | :--- |
| **Spec ID** | `002-wa-target-geometry-and-rectification` |
| **Spec Link** | [`spec.md`](./spec.md) |
| **Status** | `Completed` |
| **Constitution Version** | `1.0.0` |
| **Author** | Maintainer + AI Architect |
| **Updated** | `2026-12-18` |

---

## 1. Constitution Compliance Check (Mandatory Gate)

Verify every item against [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md):

- [x] **Precision-First (Art. I.1–I.2)**: Poor target fits fail cleanly (`TargetDetectionFailed`) or flag `severe_target_distortion = true` with conservatively calibrated `homography_uncertainty_norm`. Thresholds are never tuned on `eval_holdout`.
- [x] **Library-First Offline Core (Art. I.3, IV.1)**: Geometry, target detection, rectification, and overlay rendering live in `archery-core`; `archery-cli` only parses `inspect-target` args and writes formatted output/PNGs.
- [x] **Strictly CPU-Only & Deterministic (Art. IV.4)**: Pure CPU Rust code; RANSAC uses `rand_chacha::ChaCha8Rng::seed_from_u64(0xA8C4_E810_0002)` and deterministic sorting of sampled candidate points.
- [x] **No Unapproved Native C++ CV Bindings (Art. IV.2)**: Uses pure-Rust `image` + `nalgebra` + `rand_chacha` only — **zero OpenCV / native C++ bindings**.
- [x] **Zero Production `.unwrap()` / `.expect()` (Art. IV.1)**: All math/image failures propagate cleanly via `ScorerError` (`thiserror`).
- [x] **Golden Dataset Split Hygiene (Art. V.1)**: All parameter tuning and visual inspection occur strictly on synthetic data and the 7 `dev_validation` images; the 6 `eval_holdout` images are touched only once for final verification without tuning on them. Raw `.jpg` files in `test_data/` are never modified.
- [x] **AGPL-3.0 Dependency Audit (Art. VII.2)**: `image`, `nalgebra`, `rand`, and `rand_chacha` are all `MIT OR Apache-2.0`, enforced via `cargo deny check`.
- [x] **Open `[NEEDS CLARIFICATION]` Items**: Zero remaining in `spec.md`.

---

## 2. Architecture & Module Design

### 2.1 Affected Crates & Modules
- `crates/archery-core/src/`:
  - `error.rs`: Add `TargetDetectionFailed(String)` and `ImageDecode(String)` variants to `ScorerError`.
  - `geometry.rs` *(new)*: `Homography` (`nalgebra::Matrix3<f64>` forward `target -> image` and inverse `image -> target`), DLT (`solve_homography_dlt`) with Hartley coordinate normalization, bilinear `rectify_image(img, &homography, size_px, ring1_radius_px)`.
  - `target_detect.rs` *(new)*: Full pure-Rust WA 10-ring target localization, boundary extraction, RANSAC + Huber nonlinear homography refinement, distortion/uncertainty estimation, and `TargetGeometryReport`.
  - `overlay.rs` *(new)*: Pure-Rust drawing primitives (anti-aliased / crisp Bresenham circles, lines, crosshairs, reprojected ring curves sampled along `θ ∈ [0, 2π)` through `H`) producing PNG-writable `RgbImage`s.
  - `lib.rs`: Export new public types and functions.
- `crates/archery-cli/src/`:
  - `cli.rs`: Add `InspectTarget` subcommand (`<IMAGE>`, `--target-diameter-cm`, `--debug-image`, `--rectified-image`, `--format`).
  - `format.rs`: Add `format_target_geometry_text(&TargetGeometryReport)`.
  - `main.rs`: Handle `InspectTarget` and map `TargetDetectionFailed` to exit code `3`, `ImageDecode` to exit code `2`.

### 2.2 Target Detection & Rectification Algorithm (`target_detect.rs`)

1. **Preprocessing & Deterministic Working Scale**:
   - Load image via `image::ImageReader` (auto-detect JPEG/PNG/WebP, apply EXIF orientation if needed or keep standard RGB8).
   - Downsample proportionally to max dimension `~960 px` using deterministic triangle/bilinear resampling for speed and noise smoothing while keeping exact scale factor `s` back to original full-resolution pixel coordinates.
2. **Illumination-Robust Color Classification (HSV + Lab-like Chromaticity)**:
   - Classify each pixel into `{Gold, Red, Blue, Black, White, Other}` using hue, saturation, and normalized luminance thresholds calibrated to handle bright sunlight vs. tree shadows (as seen in `test_data/`).
3. **Core-Anchored Connected-Component Filtering (Rejecting Background Clutter)**:
   - Note from `test_data/` inspection: outdoor scenes contain a **blue barrel** below the target butt and **blue building trim** in the upper right, plus sky/trees.
   - To guarantee background blue objects never corrupt ring fits:
     - Locate candidate **Red** / **Gold** connected components first (since Gold + Red form a compact, unique concentric core at the center of WA targets).
     - Score candidate target cores by compactness, Gold-inside-Red containment, and surrounding Blue/Black radial symmetry.
     - Restrict outer ring sampling (`Blue↔Black`, `Black↔White`) to a generous bounding region anchored around the winning Gold/Red core!
4. **Concentric Color-Boundary Extraction with Border Exclusion**:
   - Exclude any pixel within `8 px` of the image frame borders (`x < 8 || x >= w - 8 || y < 8 || y >= h - 8`) so cropped white/black outer rings never emit false edge arcs.
   - Extract sub-pixel transition points along radial/scanline gradients for the 4 concentric color transitions:
     - `Gold ↔ Red` ($R = 0.20$)
     - `Red ↔ Blue` ($R = 0.40$)
     - `Blue ↔ Black` ($R = 0.60$)
     - `Black ↔ White` ($R = 0.80$)
   - Deterministically sort and subsample boundary points per ring (e.g., max 256 points per boundary, sorted by `(ring_id, angle_from_coarse_center, x, y)`) so RANSAC input order is 100% deterministic.
5. **Deterministic RANSAC + Huber Nonlinear Homography Refinement**:
   - Initialize affine/ellipse center and radii from the Gold/Red and Red/Blue boundary clouds.
   - Run fixed-seed RANSAC (`ChaCha8Rng::seed_from_u64(0xA8C4_E810_0002)`, e.g., 400 iterations) sampling minimal correspondences across angular sectors to reject arrow shafts, shadows, and punctures, finding an initial projective homography `H_0` (`target_plane -> image_px`) with canonical orientation (`+x` right, `+y` down/up aligned to image axes so orientation is unique!).
   - Refine the 8 degrees of freedom of `H` (parameterized cleanly via 4 canonical target corners `(±1, ±1)` mapped to image coordinates `(u_k, v_k)` using damped Gauss-Newton / Levenberg-Marquardt with Huber loss $\rho_\delta(e_i)$ where $e_i = \|H^{-1}(u_i, v_i)\| - R_{c_i}$).
     *(Parameterizing `H` by the 4 image positions of `(±1, ±1)` cleanly eliminates scale ambiguity and gauge freedom while guaranteeing projective smoothness!)*
6. **Quality Metrics & Precision-First Rejection**:
   - Compute `inlier_rmse_norm`, `inlier_p95_norm`, per-boundary inlier counts, and `angular_coverage` (fraction of 36 angular `10°` sectors containing at least one inlier).
   - Reject (`ScorerError::TargetDetectionFailed`) if total inliers `< 40`, fewer than `2` distinct ring boundaries have inliers, or `angular_coverage < 0.35`.
   - Flag `severe_target_distortion = inlier_p95_norm > 0.025 || angular_coverage < 0.50`.
   - Set `homography_uncertainty_norm = (inlier_p95_norm * 1.25).max(0.003)` (conservative upper bound for Spec `003` line-cutter interval propagation).
   - Emit warning if outer rings `1` or `2` project outside image bounds (`cropped_outer_rings`).

### 2.3 Canonical Rectification & Debug Overlay (`overlay.rs`)
- **Rectified Canvas**: `1024×1024` RGB PNG where target `(0, 0)` maps to `(512, 512)` and normalized radius `1.00` maps to `460.0 px` (leaving ~52 px margin around ring `1` for `M` miss arrows).
- **Reprojected Debug Image**: Draws original photo with crisp high-contrast concentric rings (`X`, `10`..`1`) sampled via `H.target_to_image(...)`, center crosshair, and optional inlier dot markers (green = inlier, yellow/red = rejected outlier or distortion warning banner).

---

## 3. Dependency & AGPL-3.0 License Audit

| Dependency / Artifact | Kind | Version | License | AGPL-3.0 Compatible? | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `image` | Crate | `0.25` (`default-features = false`, `["jpeg", "png", "webp"]`) | `MIT OR Apache-2.0` | Yes | Pure-Rust image decoding/encoding |
| `nalgebra` | Crate | `0.33` | `MIT OR Apache-2.0` | Yes | `3×3` homography linear algebra & LM refinement |
| `rand` | Crate | `0.8` or `0.9` | `MIT OR Apache-2.0` | Yes | Deterministic RNG trait for RANSAC |
| `rand_chacha` | Crate | `0.3` or `0.9` | `MIT OR Apache-2.0` | Yes | Fixed-seed cross-platform PRNG |

*(Note: verify exact `rand` / `rand_chacha` compatibility with `proptest` already in `Cargo.lock` to minimize duplicate versions in `cargo-deny`.)*

---

## 4. TDD & Golden-Dataset Evaluation Plan

1. **Synthetic Perspective & Stress Generator (in `crates/archery-core/tests/`)**:
   - Generates crisp synthetic WA 10-ring full target images warped by arbitrary known ground-truth homographies `H_gt` with:
     - Perspective tilt (up to `30°`),
     - Cropped outer white rings (`1`/`2` clipped off frame edges),
     - Simulated gold center punctures,
     - Diagonal dark arrow shafts + cast shadows across rings,
     - Non-target distractors (blue rectangle outside target).
   - Asserts `H_recovered` maps known ring test points to within `< 0.008` normalized radial error, rejects blank/non-target images with `TargetDetectionFailed`, flags severe synthetic barrel/wave warp with `severe_target_distortion = true`, and produces byte-identical JSON across runs.
2. **CLI Integration Tests (`archery-cli/tests/cli_contracts.rs`)**:
   - `inspect-target` on synthetic skewed PNG succeeds (`exit 0`), writes valid PNGs to `--debug-image` and `--rectified-image`, outputs clean JSON on `stdout`, and exits `3` on a blank noise image.
3. **Real Outdoor Evaluation (`test_data/`)**:
   - Phase A (`dev_validation` — 7 images): Run `inspect-target` on all 7 `dev_validation` photos (`photo_13, 12, 10, 8, 6, 4, 2`), verify `inlier_rmse_norm <= 0.015`, inspect all 7 generated debug overlays and rectified images visually using `read_file` to confirm ring alignment on cropped/worn/shadowed faces.
   - Phase B (`eval_holdout` — 6 images): Once `dev_validation` passes cleanly, run a single non-tuned verification pass on the 6 `eval_holdout` photos (`photo_11, 9, 7, 5, 3, 1`) and visually inspect overlays to confirm generalization without overfitting.

---

## 5. Debug Overlay Verification Plan

- Generate `--debug-image` and `--rectified-image` into `/tmp` or `<artifactDir>/scratch/` for every `dev_validation` image and inspect them directly via `read_file` to confirm:
  1. Target center (`X` center) aligns cleanly with the physical center of the punctured gold face;
  2. Reprojected rings `X`, `10`..`1` track the printed ring hairlines across perspective skew and cropped edges;
  3. The blue barrel below the target in `test_data/` is completely ignored.

---

## 6. Risks & Re-Plan Triggers

- **Known Risks**:
  - Outdoor sunlight + deep shadow on the same target face (e.g., `photo_1`, `photo_3`, `photo_10`) can shift raw RGB/HSV values across shadow boundaries; adaptive local/chromaticity normalization may be needed if global thresholds miss shadowed blue/red rings.
  - Heavy gold puncture wear reduces bright yellow pixel density inside `0.00..0.10`; anchoring on the `0.20` (Gold/Red) + `0.40` (Red/Blue) rings mitigates this.
- **Re-Plan Triggers**:
  - Any `dev_validation` photo fails target localization or shows misaligned ring overlays (`inlier_rmse_norm > 0.02` or visible visual ring shift) after implementing the initial HSV/RANSAC/LM pipeline.
  - Any dependency added in Spec `002` fails `cargo deny check`.
