# Implementation Plan: CPU-Only ONNX Arrow Detector, Hybrid Fusion & Offline Training

| Field | Value |
| :--- | :--- |
| **Spec ID** | `005-onnx-arrow-detector` |
| **Spec Link** | [`spec.md`](./spec.md) |
| **Status** | `Completed` |
| **Constitution Version** | `1.0.0` |
| **Author** | Maintainer + AI Architect |
| **Updated** | `2026-12-18` |

---

## 1. Constitution Compliance Check (Mandatory Gate)

Verify every item against [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md) before writing tasks or code:

- [x] **Precision-First (Art. I.1–I.2)**: `decode_onnx_detections` abstains on occlusion (`occluded_prob >= max_occlusion_prob` or crossing clearance) and low confidence (`< min_confidence`); `HybridArrowDetector` abstains whenever classical and ML disagree beyond `max_disagreement_norm`.
- [x] **Library-First Offline Core (Art. I.3, IV.1)**: `onnx_detect.rs` (`OnnxArrowDetector`, `HybridArrowDetector`, SHA-256 verification, preprocessing, NMS decoder) lives strictly in `archery-core`; zero runtime Python or network calls.
- [x] **Strictly CPU-Only & Deterministic (Art. IV.4)**: `ort` uses `default-features = false, features = ["std", "load-dynamic"]` with `CPUExecutionProvider` (`1` intra / `1` inter thread); deterministic bilinear NCHW preprocessing, NMS tie-breaking, and canonical ordering.
- [x] **No Unapproved Native C++ CV Bindings (Art. IV.2)**: Uses pure-Rust preprocessing and `ort` (dynamically loading CPU ONNX Runtime shared library, as explicitly authorized by Constitution Art. IV.2 & IV.4).
- [x] **Zero Production `.unwrap()` / `.expect()` (Art. IV.1)**: `Mutex` lock failures, missing/corrupt model weights, tensor shape errors, and checksum mismatches map cleanly to `ScorerError` variants via `thiserror`.
- [x] **Golden Dataset Split Hygiene (Art. V.1)**: `training/` scripts generate purely synthetic data and explicitly ban `eval_holdout`; raw `test_data/` `.jpg` files remain untouched.
- [x] **AGPL-3.0 Dependency Audit (Art. VII.2)**: `ort` (`=2.0.0-rc.15`, `MIT OR Apache-2.0`) and `sha2` (`0.10`, `MIT OR Apache-2.0`) audited across all 5 `deny.toml` targets via `cargo-deny --offline check`.
- [x] **Open `[NEEDS CLARIFICATION]` Items**: Zero remaining in `spec.md`.

---

## 2. Architecture & Module Design

### 2.1 Affected Crates & Files
- `Cargo.toml` & `crates/archery-core/Cargo.toml`: Add `ort = { version = "=2.0.0-rc.15", default-features = false, features = ["std", "load-dynamic"] }` and `sha2 = "0.10"`.
- `crates/archery-core/src/`:
  - `error.rs`: Add `InvalidModelConfig`, `ModelChecksumMismatch`, `InferenceFailed`.
  - `onnx_detect.rs` *(new)*: `OnnxDetectorConfig`, `RawOnnxDetection`, `HybridDetectorConfig`, `OnnxArrowDetector`, `HybridArrowDetector`, `compute_sha256_hex`, `verify_model_sha256`, `read_sidecar_sha256`, `rectified_to_nchw_rgb`, `decode_onnx_detections`.
  - `lib.rs`: Re-export Spec `005` public API.
- `crates/archery-cli/src/`:
  - `cli.rs`: `DetectorKind`, `--detector`, `--onnx-model`, `--onnx-sha256`, `--ort-dylib-path` on `Commands::Score` and `Commands::EvalDataset`.
  - `main.rs`: Exit-code mapping (`2` for config/checksum, `3` for inference failure), `RuntimeDetector`, CLI wiring.
- `training/` *(isolated offline only)*: `pyproject.toml`, `README.md`, `generate_synthetic_dataset.py`, `export_contract_onnx.py`.

---

## 3. Dependency & AGPL-3.0 License Audit

| Dependency / Artifact | Kind | Version | License | AGPL-3.0 Compatible? | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ort` | Crate | `=2.0.0-rc.15` | `MIT OR Apache-2.0` | Yes | CPU-only dynamic ONNX Runtime wrapper (`load-dynamic`). |
| `sha2` | Crate | `0.10` | `MIT OR Apache-2.0` | Yes | Cryptographic SHA-256 verification of `.onnx` weights before loading. |

---

## 4. TDD & Golden-Dataset Evaluation Plan

1. **Unit & Mock Detector Tests (`onnx_and_hybrid_tests.rs`)**: SHA-256 verification & `.sha256` sidecar parsing, NCHW RGB preprocessing determinism, NMS/floor/occlusion/confidence decoding, `HybridArrowDetector` abstention resolution vs. conflict abstention, and missing-file/bad-checksum rejection prior to session init.
2. **CLI Contract Tests (`cli_contracts.rs`)**: Exit `2` validation on `--detector onnx|hybrid` for missing `--onnx-model`, missing SHA-256 checksum, and checksum mismatch across `score` and `eval-dataset`.
3. **Golden Dataset Regression (`test_data/ground_truth.json`)**: Verify `eval-dataset` on `dev-validation` and `eval-holdout` maintains `100.0%` precision (`>= 99.0%`) and `determinism_verified == true`.
4. **Offline Training Generator Verification**: Run `python3 training/generate_synthetic_dataset.py --count 2 --seed 42 --out-dir ...` into `scratch/` to validate offline label generation.

---

## 5. Risks & Re-Plan Triggers

- **Re-Plan Triggers**: If `ort = "=2.0.0-rc.15"` is unavailable on crates.io, introduces an AGPL-3.0-incompatible transitive license in `cargo-deny`, or fails to compile on Rust `1.100.1`.
