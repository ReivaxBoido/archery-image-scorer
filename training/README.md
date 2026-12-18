# Offline Training & ONNX Export (`training/`)

> **Constitution Boundary (Art. IV.3 & V.1)**: All Python scripts here run strictly **offline** and **outside** production Rust execution (`archery-core` / `archery-cli`). Never run or import `training/` from Rust, and **NEVER** read, train on, calibrate against, or augment images designated as `eval_holdout` in `test_data/`.

---

## `OnnxModelContract` v1.0.0

Every `.onnx` model consumed by `archery-core::OnnxArrowDetector` must obey:

| Tensor | Name | Shape | Dtype | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| Input | `"image"` | `[1, 3, H, W]` (default `H=W=512`) | `float32` | Bilinear-resized planar NCHW RGB (`[0.0, 1.0]`) from canonical `1024×1024` rectified target |
| Output | `"detections"` | `[1, N, 7]` (or `[N, 7]`) | `float32` | `[entry_x_norm, entry_y_norm, tail_x_norm, tail_y_norm, tip_uncertainty_norm, confidence, occluded_prob]` |

### Coordinate Convention
- `(0.0, 0.0)` is the canonical WA target center; `r = 1.0` is outer ring-1 radius (`460.0 px` on the `1024×1024` rectified plane).
- `confidence` and `occluded_prob` are probabilities in `[0.0, 1.0]`.
- Every exported `.onnx` model must be accompanied by its SHA-256 checksum (written to `<model>.onnx.sha256` or passed via `--onnx-sha256`).
- Model weights and external datasets must be GNU AGPL-3.0 compatible.
