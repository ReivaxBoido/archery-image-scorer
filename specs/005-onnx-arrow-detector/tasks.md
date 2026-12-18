# Task Breakdown: CPU-Only ONNX Arrow Detector, Hybrid Fusion & Offline Training

| Field | Value |
| :--- | :--- |
| **Spec ID** | `005-onnx-arrow-detector` |
| **Plan Link** | [`plan.md`](./plan.md) |
| **Branch** | `005-onnx-arrow-detector` |
| **Updated** | `2026-12-18` |

**Legend**:
- `[P]` — Can execute in parallel with sibling `[P]` tasks in the same phase
- `[TDD]` — Test-first task (must be written and observed failing before implementing production code)
- `[EVAL]` — Offline generator / golden dataset regression task

---

## Phase 1: Merge, Branch Setup, Deps & Stubs
- [x] `T001` Fast-forward merge branches `001`–`004` into `main`, push `main`, and branch `005-onnx-arrow-detector`
- [x] `T002` Author Spec `005` `spec.md`, `plan.md`, `tasks.md` and register `005` in `specs/README.md`
- [x] `T003` Add `ort` (`=2.0.0-rc.15`, `std` + `load-dynamic`) & `sha2` (`0.10`), run `cargo fetch`, and pass `cargo-deny --offline check`
- [x] `T004` Add `InvalidModelConfig`, `ModelChecksumMismatch`, `InferenceFailed` in `error.rs` and stub `onnx_detect.rs` in `archery-core`

## Phase 2: Failing Tests (Red — Must Fail First)
- [x] `T005` `[TDD]` `[P]` Write failing unit & mock tests in `crates/archery-core/tests/onnx_and_hybrid_tests.rs`
- [x] `T006` `[TDD]` `[P]` Add ONNX/Hybrid flag & checksum CLI contract tests in `crates/archery-cli/tests/cli_contracts.rs`
- [x] `T007` Run `cargo test --workspace --offline` and confirm Spec `005` tests fail as expected (Red)

## Phase 3: Core Implementation & Offline Training (`archery-core`, `archery-cli`, `training/`)
- [x] `T008` Implement SHA-256 verification, NCHW preprocessing, NMS decoder, `OnnxArrowDetector`, and `HybridArrowDetector` in `onnx_detect.rs`
- [x] `T009` Wire `DetectorKind`, `--detector`, `--onnx-model`, `--onnx-sha256`, `--ort-dylib-path`, and exit codes in `archery-cli`
- [x] `T010` `[P]` Create isolated offline `training/` scaffolding (`pyproject.toml`, `README.md`, `generate_synthetic_dataset.py`, `export_contract_onnx.py`)
- [x] `T011` Verify `onnx_and_hybrid_tests.rs`, `cli_contracts.rs`, and full `cargo test --workspace --offline` pass (Green)

## Phase 4: Verification & Quality Gates (Mandatory)
- [x] `T012` Run `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets --all-features --offline -- -D warnings`
- [x] `T013` `[EVAL]` Verify `training/generate_synthetic_dataset.py` into `scratch/` and confirm `eval-dataset` (`dev-validation` & `eval-holdout`) precision ≥ 99.0% + determinism
- [x] `T014` Run `cargo-deny --offline check`, finalize `specs/005-onnx-arrow-detector/` docs, and confirm `LICENSE` / `test_data/` are untouched
