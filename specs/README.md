# Feature Specifications (`specs/`)

All production code in `archery-image-scorer` is governed by **Spec-Driven Development (SDD)** as defined in [`.specify/memory/constitution.md`](../.specify/memory/constitution.md).

## How to Start a New Feature

1. Create a feature branch `<NNN>-<feature-slug>` (e.g., `001-workspace-and-golden-dataset`).
2. Create `specs/<NNN>-<feature-slug>/` containing:
   - `spec.md` — copied from [`.specify/templates/spec-template.md`](../.specify/templates/spec-template.md)
   - `plan.md` — copied from [`.specify/templates/plan-template.md`](../.specify/templates/plan-template.md) (after all `[NEEDS CLARIFICATION]` items are resolved)
   - `tasks.md` — copied from [`.specify/templates/tasks-template.md`](../.specify/templates/tasks-template.md)
3. Follow TDD / Eval-First implementation and pass all Article V verification gates before merging.

---

## Specification Index

| ID | Feature | Branch | Status | Links |
| :--- | :--- | :--- | :--- | :--- |
| `001` | Workspace, Core Scoring Engine, and Golden Dataset Harness | `001-workspace-and-golden-dataset` | `Implemented` | [`spec.md`](./001-workspace-and-golden-dataset/spec.md), [`plan.md`](./001-workspace-and-golden-dataset/plan.md), [`tasks.md`](./001-workspace-and-golden-dataset/tasks.md) |
| `002` | World Archery Target Geometry & Homography Rectification | `002-wa-target-geometry-and-rectification` | `Implemented` | [`spec.md`](./002-wa-target-geometry-and-rectification/spec.md), [`plan.md`](./002-wa-target-geometry-and-rectification/plan.md), [`tasks.md`](./002-wa-target-geometry-and-rectification/tasks.md) |
| `003` | Arrow Detection, Scoring Pipeline & Annotated Overlays | `003-arrow-detection-and-scoring` | `Implemented` | [`spec.md`](./003-arrow-detection-and-scoring/spec.md), [`plan.md`](./003-arrow-detection-and-scoring/plan.md), [`tasks.md`](./003-arrow-detection-and-scoring/tasks.md) |
| `004` | Multi-Angle End Fusion & CLI Polish | `004-multi-angle-fusion-and-cli` | `Implemented` | [`spec.md`](./004-multi-angle-fusion-and-cli/spec.md), [`plan.md`](./004-multi-angle-fusion-and-cli/plan.md), [`tasks.md`](./004-multi-angle-fusion-and-cli/tasks.md) |
| `005` | CPU-Only ONNX Arrow Detector, Hybrid Fusion & Offline Training | `005-onnx-arrow-detector` | `Implemented` | [`spec.md`](./005-onnx-arrow-detector/spec.md), [`plan.md`](./005-onnx-arrow-detector/plan.md), [`tasks.md`](./005-onnx-arrow-detector/tasks.md) |

---

## Suggested Starter Roadmap

1. **`001-workspace-and-golden-dataset`**: Initialize the Rust Cargo workspace (`archery-core`, `archery-cli`), `rust-toolchain.toml`, `deny.toml` (AGPL-3.0 hygiene), core target face schemas (`wa_10_ring_full`), JSON output contract, and the versioned ground-truth manifest & evaluation harness for `test_data/`.
2. **`002-wa-target-geometry-and-rectification`**: Classical CV target-face localization, ellipse/homography rectification under perspective skew, partial ring cropping, and heavy gold wear, plus ring overlay rendering.
3. **`003-arrow-detection-and-scoring`**: Hybrid arrow entry-point localization (with CPU-only `ort` ONNX inference + uncertainty estimation), WA line-cutter rule scoring (`X`, `10`–`1`, `M`, `?`), `--expected-arrows N` handling, and annotated debug overlays.
4. **`004-multi-angle-fusion-and-cli`**: Multi-angle target-end fusion (`--multi-angle`), batch processing, human-readable CLI summaries, and end-to-end calibration benchmarks.
