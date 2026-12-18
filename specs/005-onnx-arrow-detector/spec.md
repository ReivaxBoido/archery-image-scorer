# Feature Specification: CPU-Only ONNX Arrow Detector, Hybrid Fusion & Offline Training

| Field | Value |
| :--- | :--- |
| **Spec ID** | `005-onnx-arrow-detector` |
| **Branch** | `005-onnx-arrow-detector` |
| **Status** | `Implemented` |
| **Constitution Version** | `1.0.0` |
| **Created** | `2026-12-18` |
| **Updated** | `2026-12-18` |

---

## 1. Summary & Goal

Implement a strictly CPU-only, deterministic **ONNX Runtime (`ort`)** arrow entry-point detector (`OnnxArrowDetector`) and a precision-preserving **Hybrid** detector (`HybridArrowDetector`, combining Spec `003`'s `ClassicalArrowDetector` with ML inference) behind `archery-core::ArrowDetector`, enforce cryptographic **SHA-256 weight verification** prior to session initialization, wire `--detector classical|onnx|hybrid`, `--onnx-model`, `--onnx-sha256`, and `--ort-dylib-path` into `archery-cli`, and establish an isolated offline `training/` pipeline for synthetic data generation and ONNX export.

---

## 2. User Scenarios & Acceptance Criteria

### Scenario 1: Pinned SHA-256 CPU-Only ONNX Inference (`--detector onnx`)
- **Given**: A verified `.onnx` weights file matching `OnnxModelContract` v1.0.0 and its 64-hex-character SHA-256 checksum (via `--onnx-sha256` or `<model>.onnx.sha256` sidecar).
- **When**: `OnnxArrowDetector` initializes and runs on a rectified `1024×1024` target image (standalone or via `archery-image-scorer score` / `eval-dataset`).
- **Then**:
  - Missing model file -> `ScorerError::Io` (CLI exit `2`); missing/malformed checksum -> `ScorerError::InvalidModelConfig` (CLI exit `2`); mismatched bytes -> `ScorerError::ModelChecksumMismatch` (CLI exit `2`) **before** initializing any ONNX Runtime session.
  - Session runs strictly on `CPUExecutionProvider` with `intra_threads = 1` and `inter_threads = 1` (`load-dynamic`), zero GPU/CoreML/CUDA providers, and zero network calls.
  - Rectified `1024×1024` RGB image is deterministically bilinear-resized to `[1, 3, H, W]` (`H = W = 512` default) in normalized `[0.0, 1.0]` CHW order.
  - Output tensor (`[1, N, 7]` or `[N, 7]`: `[entry_x_norm, entry_y_norm, tail_x_norm, tail_y_norm, tip_uncertainty_norm, confidence, occluded_prob]`) is decoded with deterministic NMS (`nms_radius_norm = 0.025`), uncertainty flooring (`min_tip_uncertainty_norm = 0.005`), crossing/occlusion checks, and canonical ordering.

### Scenario 2: Conservative Hybrid Classical + ML Detector (`--detector hybrid`)
- **Given**: `ClassicalArrowDetector` and an ML `ArrowDetector` (e.g., `OnnxArrowDetector` or mock `ArrowDetector`) inside `HybridArrowDetector`.
- **When**: `HybridArrowDetector::detect_arrows` runs.
- **Then**:
  - Classical + ML detections within `match_radius_norm = 0.040` are paired deterministically.
  - If classical abstained while ML is confident (`>= min_confidence`) and unobstructed (`occluded_prob < max_occlusion_prob`), Hybrid promotes the ML entry point to confirmed (`?` recall improved safely).
  - If both are confirmed and agree within `max_disagreement_norm = 0.025`, Hybrid averages entry coordinates and inflates `tip_uncertainty_norm` by `hypot(..., half_spread)`.
  - If both are confirmed and disagree beyond `max_disagreement_norm`, Hybrid **abstains as `?`** (`AbstainReason::LowDetectionConfidence`), never guessing between conflicting detectors.
  - Unmatched confirmed classical detections are preserved; unmatched ML-only detections also surface cleanly when confident & unobstructed (or abstained if low confidence/occluded).

### Scenario 3: Isolated Offline `training/` Scaffolding
- **Given**: Need to generate training data and export ONNX weights conforming to `OnnxModelContract` v1.0.0 without touching `eval_holdout`.
- **When**: Contributors run `training/generate_synthetic_dataset.py` or `training/export_contract_onnx.py`.
- **Then**:
  - Scripts run completely outside the Rust crates using deterministic `--seed` parameters, output rectified `1024×1024` samples + 7-column JSON labels, write `<model>.onnx.sha256`, and strictly enforce split hygiene banning `test_data/` `eval_holdout` images.

---

## 3. Archery Domain & Real-World Edge Cases

- **Target Face(s) Covered**: All `wa_10_ring_full` faces processed on `1024×1024` canonical target space.
- **Line-Cutter Rule Handling**: `tip_uncertainty_norm` floored at `min_tip_uncertainty_norm = 0.005` combines with `homography_uncertainty_norm` into Spec `001` shaft-radius boundary evaluation.
- **Entry-Point vs. Shaft/Shadow Distinction**: Output contract explicitly predicts `(entry_x_norm, entry_y_norm)` and `(tail_x_norm, tail_y_norm)` plus `occluded_prob` so shadows and occlusions never become entry points.
- **Real-World Stress Conditions**:
  - [x] Heavily punctured / torn target faces (gold `10`/`X` wear)
  - [x] Harsh outdoor shadows & arrow shaft shadows
  - [x] Perspective skew, wavy/wrinkled face, and edge curling
  - [x] Partially cropped outer white rings (`1`/`2`)
  - [x] Tight arrow groupings & overlapping shafts/fletchings (`occluded_prob` + crossing clearance)

---

## 4. Abstention (`?`) & Precision Requirements

- **Precision Mandate**: Non-`?` precision target remains **≥ 99.0%**.
- **Required `?` Triggers**:
  - `occluded_entry_point`: `occluded_prob >= max_occlusion_prob` (`0.35`) OR decoded tip lies within `config.occlusion_clearance_px` of another detected shaft segment.
  - `low_detection_confidence`: Decoded confidence in `[score_floor, min_confidence)` (`0.25..0.85`), or `HybridArrowDetector` classical-vs-ML disagreement (`> max_disagreement_norm = 0.025`).
  - `ambiguous_line_cutter`, `severe_target_distortion`, `multi_angle_conflict`, `missing_expected_arrow`: Preserved end-to-end through `pipeline.rs` and `multi_angle.rs`.
- **`--expected-arrows N` Behavior**: Identical to Specs `003`/`004`.

---

## 5. I/O & Debug Overlay Contracts

- **`OnnxModelContract` v1.0.0**:
  - Input tensor `"image"`: `float32[1, 3, 512, 512]` (RGB `[0.0, 1.0]`, bilinear resized from `1024×1024`).
  - Output tensor `"detections"`: `float32[1, N, 7]` (or `[N, 7]`) with columns `[entry_x_norm, entry_y_norm, tail_x_norm, tail_y_norm, tip_uncertainty_norm, confidence, occluded_prob]`.
- **CLI Additions (`score` & `eval-dataset`)**:
  - `--detector classical|onnx|hybrid` (default `classical`)
  - `--onnx-model <PATH>`
  - `--onnx-sha256 <HEX64>` (falls back to `<onnx-model>.sha256`)
  - `--ort-dylib-path <PATH>`
- **Exit Codes**:
  - `InvalidModelConfig` / `ModelChecksumMismatch` -> exit `2`
  - `InferenceFailed` -> exit `3`

---

## 6. Cross-Platform CPU Determinism Requirements

- `ort` configured with `default-features = false, features = ["std", "load-dynamic"]` (no `CUDA`, `TensorRT`, `CoreML`, `DirectML`, or `Metal` features).
- Session explicitly configures `CPUExecutionProvider` only with `with_intra_threads(1)` and `with_inter_threads(1)`.
- Preprocessing (`rectified_to_nchw_rgb`), NMS tie-breaking, hybrid pairing tie-breaking, and canonical `DetectedArrow` sorting are 100% deterministic.

---

## 7. Out of Scope

- Bundling large pre-trained `.onnx` binary weights into Git history.
- Training on `test_data/` `eval_holdout`.
- Indoor 3-spot / Vegas faces.

---

## 8. `[NEEDS CLARIFICATION]` Tracker

- None.
