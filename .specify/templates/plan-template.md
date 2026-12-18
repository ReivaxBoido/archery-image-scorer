# Implementation Plan: <Feature Title>

| Field | Value |
| :--- | :--- |
| **Spec ID** | `<NNN>-<feature-slug>` |
| **Spec Link** | [`spec.md`](./spec.md) |
| **Status** | `Draft` \| `Approved` \| `In Progress` \| `Completed` |
| **Constitution Version** | `1.0.0` |
| **Author** | |
| **Updated** | `YYYY-MM-DD` |

---

## 1. Constitution Compliance Check (Mandatory Gate)

Verify every item against [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md) before writing tasks or code:

- [ ] **Precision-First (Art. I.1–I.2)**: Abstention (`?`) paths preserve ≥ 99.0% non-`?` precision; no threshold lowering or `test_data/` overfitting.
- [ ] **Library-First Offline Core (Art. I.3, IV.1)**: Core logic lives in pure Rust library crate (`archery-core`); CLI remains a thin wrapper; zero network/telemetry calls.
- [ ] **Strictly CPU-Only & Deterministic (Art. IV.4)**: CPU Execution Provider only for `ort`; fixed deterministic RNG seeds; canonical output sorting for byte-identical JSON across macOS, Linux, Windows.
- [ ] **No Unapproved Native C++ CV Bindings (Art. IV.2)**: Pure-Rust CV crates used, OR an explicit ADR below proves cross-platform CPU buildability.
- [ ] **Zero Production `.unwrap()` / `.expect()` (Art. IV.1)**: Recoverable errors modeled with `thiserror` and propagated via `Result`.
- [ ] **Golden Dataset Split Hygiene (Art. V.1)**: Raw `test_data/` files untouched; `eval_holdout` never used for training/threshold tuning.
- [ ] **AGPL-3.0 Dependency Audit (Art. VII.2)**: All new crates, models, and datasets verified compatible with GNU AGPL-3.0.
- [ ] **Open `[NEEDS CLARIFICATION]` Items**: Zero remaining in `spec.md`.

---

## 2. Architecture & Module Design

### 2.1 Affected Crates & Modules
<!-- Detail changes in archery-core, archery-cli, eval/, and (if applicable) offline training/. -->

### 2.2 Data Structures & Contracts
<!-- Define Rust types, serialized JSON schema changes, error variants, and target face config structures. -->

### 2.3 Algorithm & Pipeline Details
<!-- Detail classical CV geometry, ONNX model I/O contracts (and pinned SHA-256), fixed RNG seeds, line-cutter uncertainty math, and multi-angle fusion rules. -->

### 2.4 Architecture Decision Records (ADRs)
<!-- Record any non-trivial choice (especially if introducing new dependencies or calibration models). -->

---

## 3. Dependency & AGPL-3.0 License Audit

| Dependency / Artifact | Kind (Crate / ONNX / Dataset) | Version / SHA-256 | License | AGPL-3.0 Compatible? | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `<example>` | Crate | `x.y.z` | `MIT OR Apache-2.0` | Yes | |

---

## 4. TDD & Golden-Dataset Evaluation Plan

1. **Unit & Property Tests**: (Geometric invariants, line-cutter boundary math, `--expected-arrows` padding, determinism).
2. **Contract / CLI Tests**: (JSON schema validity, stdout/stderr separation, exit codes).
3. **Golden Dataset Evaluation (`test_data/`)**:
   - Baseline metrics before change vs. target metrics after change (Non-`?` precision, `?` rate, per-abstain-reason breakdown).
   - Confirmation that `eval_holdout` remains strictly untouched during parameter tuning.

---

## 5. Debug Overlay Verification Plan

- Specify which sample images (including synthetic boundary cases and `dev_validation` photos) will have debug overlays generated and visually inspected to confirm ring alignment, entry-point placement, and `?` visibility.

---

## 6. Risks & Re-Plan Triggers

- **Known Risks**:
- **Re-Plan Triggers**: (Conditions under which implementation must pause and re-evaluate the plan.)
