# Implementation Plan: Workspace, Core Scoring Engine, and Golden Dataset Harness

| Field | Value |
| :--- | :--- |
| **Spec ID** | `001-workspace-and-golden-dataset` |
| **Spec Link** | [`spec.md`](./spec.md) |
| **Status** | `Completed` |
| **Constitution Version** | `1.0.0` |
| **Author** | Maintainer + AI Architect |
| **Updated** | `2026-12-18` |

---

## 1. Constitution Compliance Check (Mandatory Gate)

Verify every item against [`.specify/memory/constitution.md`](../../.specify/memory/constitution.md):

- [x] **Precision-First (Art. I.1–I.2)**: Analytical line-cutter interval evaluation emits `?` (`ambiguous_line_cutter`) whenever localization uncertainty $\sigma_{\text{pos}}$ straddles a ring boundary, and emits `?` for low confidence, occlusion, distortion, or missing expected arrows. Zero threshold-lowering hacks.
- [x] **Library-First Offline Core (Art. I.3, IV.1)**: All target face geometry, scoring, JSON schema contracts, and evaluation logic live in `crates/archery-core`; `crates/archery-cli` (`archery-image-scorer`) is a thin CLI wrapper. Zero network or telemetry calls.
- [x] **Strictly CPU-Only & Deterministic (Art. IV.4)**: Pure CPU Rust code with canonical sorting (`arrows`, `candidate_scores`, `warnings`) and no timestamps in JSON outputs, guaranteeing byte-identical outputs across macOS, Linux, and Windows.
- [x] **No Unapproved Native C++ CV Bindings (Art. IV.2)**: Zero native C++ dependencies; pure Rust crates only (`serde`, `serde_json`, `thiserror`, `clap`).
- [x] **Zero Production `.unwrap()` / `.expect()` (Art. IV.1)**: All recoverable errors modeled via `ScorerError` (`thiserror`) and propagated via `Result`.
- [x] **Golden Dataset Split Hygiene (Art. V.1)**: Raw photos in `test_data/` are untouched; `test_data/ground_truth.json` cleanly partitions `dev_validation` (7 images) and `eval_holdout` (6 images). Unit/CI tests use checked-in synthetic fixtures because `test_data/` is gitignored, while local CLI commands run directly against `test_data/ground_truth.json`.
- [x] **AGPL-3.0 Dependency Audit (Art. VII.2)**: Every crate listed in Section 3 uses `MIT` or `Apache-2.0` dual licenses, fully compatible with GNU AGPL-3.0 (`deny.toml` enforced via `cargo deny check`).
- [x] **Open `[NEEDS CLARIFICATION]` Items**: Zero remaining in `spec.md`.

---

## 2. Architecture & Module Design

### 2.1 Workspace & Toolchain Layout
- **Toolchain Setup (Phase 1)**:
  - Install `rustup` via Homebrew (`brew install rustup`), initialize stable toolchain, and ensure `rustfmt` + `clippy` are installed (`rustup component add rustfmt clippy`).
  - Install/enable `cargo-deny` for automated AGPL-3.0 license & advisory auditing (`deny.toml`).
- **Workspace Files**:
  - `Cargo.toml` — Workspace manifest defining `crates/archery-core` and `crates/archery-cli` with shared workspace metadata (`license = "AGPL-3.0-only"`, `edition = "2021"`, lints forbidding unsafe/unwrap patterns in library code).
  - `rust-toolchain.toml` — Pins `channel = "stable"` with `components = ["rustfmt", "clippy"]`.
  - `deny.toml` — Allows `AGPL-3.0`, `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `MPL-2.0`, `Unicode-3.0`; denies proprietary/GPL-2.0-only/unknown licenses.
  - `.gitignore` — Add `/target/` while keeping `Cargo.lock` tracked for reproducible builds across macOS, Linux, and Windows.

### 2.2 `crates/archery-core` Modules
- `src/lib.rs` — Public API re-exports and crate-level `#![deny(clippy::unwrap_used, clippy::expect_used)]` lint policy.
- `src/error.rs` — `ScorerError` (`thiserror::Error`) covering invalid configuration (`InvalidShaftDiameter`, `InvalidTargetDiameter`), IO/JSON parsing errors, manifest validation errors, and `VisionPipelineNotImplemented` (mapped to exit code `3` for `score` until Specs `002`–`003`).
- `src/target_face.rs` —
  - `TargetFaceKind` (`Wa10RingFull`, extensible for future indoor/3-spot faces).
  - `RingColor` (`Gold`, `Red`, `Blue`, `Black`, `White`, `Miss`), `RingZone` (`label`, `points`, `is_x`, `outer_radius_norm`, `color`).
  - `TargetFaceSpec::wa_10_ring_full(diameter_cm: f64)` with validated positive diameter (default `122.0 cm`) and dividing-line half-width parameter (`line_half_width_norm`).
- `src/schema.rs` —
  - `SCHEMA_VERSION = "1.0.0"`, `ScoringMode` (`Single`, `Batch`, `MultiAngle`), `ScoreLabel` (`X`, `Ten`..`One`, `Miss`, `Uncertain`), `AbstainReason` (`AmbiguousLineCutter`, `OccludedEntryPoint`, `LowDetectionConfidence`, `SevereTargetDistortion`, `MultiAngleConflict`, `MissingExpectedArrow`), `ArrowResult`, `ScoreSummary`, `ScoringResult`.
  - Canonical deterministic ordering helper: sort physical detections by `(points DESC, is_x DESC, radial_dist ASC, x ASC, y ASC)`, assign sequential `id = 1..=M`, then append any `missing_expected_arrow` entries with `id = M+1..=N`.
- `src/scoring.rs` —
  - `ScoringConfig` (`shaft_diameter_mm: f64` default `5.5` validated in `(0.0, 9.3]`, `min_confidence: f64` default `0.85`, `expected_arrows: Option<usize>`).
  - `EntryPointObservation` (`target_plane_xy: [f64; 2]`, `radial_uncertainty_norm: f64`, `confidence: f64`, `upstream_abstain: Option<AbstainReason>`).
  - `score_observations(face: &TargetFaceSpec, config: &ScoringConfig, mode: ScoringMode, source_images: Vec<String>, observations: &[EntryPointObservation]) -> Result<ScoringResult, ScorerError>`.
  - **Line-Cutter Interval Math**:
    - Convert physical shaft radius to normalized target radius:
      $$r_{\text{shaft,norm}} = \frac{\text{shaft\_diameter\_mm} / 2.0}{\text{target\_diameter\_cm} \times 10.0 / 2.0}$$
    - Let $r = \sqrt{x^2 + y^2}$ and $\sigma = \text{radial\_uncertainty\_norm} \ge 0$.
    - Innermost reachable radius: $r_{\min} = \max(0.0,\, r - r_{\text{shaft,norm}} - \sigma)$.
    - Outermost reachable inner-edge radius: $r_{\max} = \max(0.0,\, r - r_{\text{shaft,norm}} + \sigma)$.
    - Evaluate which ring zone(s) contain $r_{\min}$ and $r_{\max}$ (where touching outer edge of boundary $R_k + \text{line\_half\_width}$ promotes to ring $k$).
    - If both $r_{\min}$ and $r_{\max}$ map to the **same** ring label, emit that confirmed label; if they span **different** rings, emit `ScoreLabel::Uncertain` (`?`) with `AbstainReason::AmbiguousLineCutter` and `candidate_scores` listing all spanned rings in descending order!
- `src/eval.rs` —
  - `DatasetSplit` (`DevValidation`, `EvalHoldout`), `GroundTruthManifest`, `GroundTruthImage`.
  - `load_manifest(path)`, `validate_manifest(path)` (verifies JSON schema, image file existence relative to manifest directory, `arrow_count == scores.len()`, `total`, `x_count`, `ten_count`).
  - `evaluate_predictions(manifest, predictions, min_precision)` producing `EvalReport` (per-split and overall `total_arrows`, `confirmed_arrows`, `uncertain_arrows`, `correct_confirmed`, `non_uncertain_precision`, `abstention_rate`, `abstain_reason_counts`, `determinism_verified`, `passed`).
  - Note on arrow-to-ground-truth matching for multi-set end scores (`scores: Vec<String>` without per-arrow coordinates in `ground_truth.json`): evaluate end-level multiset matching for confirmed predictions (`correct_confirmed` = multiset intersection size of confirmed predicted scores vs ground-truth scores; errors = confirmed predictions exceeding ground-truth multiset counts), so precision accurately penalizes any wrong confirmed call while treating `?` as abstained rather than wrong.

### 2.3 `crates/archery-cli` (`archery-image-scorer`) Modules
- `src/cli.rs` — `clap` derive structs for `score`, `validate-manifest`, and `eval`.
- `src/format.rs` — Human-readable stdout table/summary renderer and deterministic pretty JSON serializer.
- `src/main.rs` — Dispatches subcommands, enforces stdout/stderr separation, and maps errors to exit codes `0` (ok), `1` (internal), `2` (CLI/validation/IO), `3` (unrecoverable target detection / pre-Spec-002 `score` stub).

### 2.4 Architecture Decision Records (ADRs)
- **ADR-001 (Pure Rust Core in Spec `001`, No Native C++ CV)**: Spec `001` avoids native C++ dependencies (`opencv-rust`) entirely, ensuring immediate cross-platform CPU builds on macOS, Linux, and Windows. Specs `002`–`003` will continue preferring pure-Rust CV crates (`image`, `imageproc`, `nalgebra`) + `ort` (CPU EP).
- **ADR-002 (Multiset Scoring Evaluation Against Image-Level Ground Truth)**: Because `test_data/ground_truth.json` records verified per-end score lists (`["X", "10", ...]`) rather than manual pixel `(x, y)` annotations for all 85 arrows, Spec `001`'s `eval` evaluates confirmed predicted multisets against ground-truth score multisets per image (and enforces `predicted_total_arrows == ground_truth.arrow_count` when `--expected-arrows` is used), keeping labeling maintainable while strictly catching every false-confident score error.

---

## 3. Dependency & AGPL-3.0 License Audit

| Dependency / Artifact | Kind | Version | License | AGPL-3.0 Compatible? | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `serde` | Crate | `1.x` | `MIT OR Apache-2.0` | Yes | Canonical serialization/deserialization |
| `serde_json` | Crate | `1.x` | `MIT OR Apache-2.0` | Yes | Versioned JSON I/O & ground-truth manifest |
| `thiserror` | Crate | `2.x` | `MIT OR Apache-2.0` | Yes | Typed library errors without `.unwrap()` |
| `clap` (`derive`) | Crate | `4.x` | `MIT OR Apache-2.0` | Yes | Thin CLI parsing (`archery-image-scorer`) |
| `proptest` | Dev-Crate | `1.x` | `MIT OR Apache-2.0` | Yes | Property tests for geometry & determinism |
| `assert_cmd` | Dev-Crate | `2.x` | `MIT OR Apache-2.0` | Yes | CLI stdout/stderr/exit-code contract tests |
| `predicates` | Dev-Crate | `3.x` | `MIT OR Apache-2.0` | Yes | Readable CLI integration assertions |
| `tempfile` | Dev-Crate | `3.x` | `MIT OR Apache-2.0` | Yes | Isolated temporary manifest/prediction tests |

---

## 4. TDD & Golden-Dataset Evaluation Plan

1. **Unit & Property Tests (`archery-core`)**:
   - `target_face`: Verify exact WA 10-ring radii (`0.05`, `0.10`, ..., `1.00`), invalid diameter rejection, and color zone mapping.
   - `scoring`:
     - Exact ring classification (`X`, `10`..`1`, `M`).
     - Line-cutter promotion (`5.5 mm` and custom up to `9.3 mm`) promoting `10` → `X`, `9` → `10`, `1` → `2` when touching inner line outside uncertainty band.
     - Uncertainty band straddling triggering `AbstainReason::AmbiguousLineCutter` with ordered `candidate_scores` and accurate `min_possible_total` / `max_possible_total`.
     - `--expected-arrows N` padding ($M < N$) and warning ($M > N$).
     - `proptest`: Monotonicity of score vs. radius, invariance of canonical sort order under shuffled input slices, and byte-identical JSON determinism across repeated calls.
2. **CLI Contract Tests (`archery-cli`)**:
   - `validate-manifest` passes on valid synthetic manifest (`exit 0`), fails cleanly on mismatched `total`/`arrow_count` or missing image (`exit 2`).
   - `eval` computes exact precision / `?` rate across `dev_validation` and `eval_holdout`, fails if precision `< --min-precision`.
   - `score` rejects invalid `--shaft-diameter-mm` (`0.0`, `-1.0`, `9.4`) with `exit 2` and cleanly returns `exit 3` for raw-image CV scoring pending Specs `002`–`003`.
3. **Local Golden Dataset Verification**:
   - Run `cargo run -p archery-cli -- validate-manifest test_data/ground_truth.json` locally to verify all 13 real photos and 85 ground-truth labels pass validation.

---

## 5. Debug Overlay Verification Plan

- Visual annotated debug image rendering (`--debug-image`) requires image decoding and target-plane rectification, which are scoped to **Spec `002`** and **Spec `003`**.
- In **Spec `001`**, verify that:
  1. `--debug-image` CLI argument parsing and output path validation work cleanly;
  2. Human-readable CLI summary output clearly highlights `?` arrows, `abstain_reason`, `candidate_scores`, and `min–max` score range.

---

## 6. Risks & Re-Plan Triggers

- **Known Risks**:
  - `rustup` installed via Homebrew on macOS requires adding Homebrew's `rustup`/Cargo `bin` directory to `PATH` and running `rustup-init` non-interactively; verify `rustc --version` and `cargo --version` before Phase 2.
  - Because `test_data/` is `.gitignore`d, automated `cargo test` MUST NOT depend on `test_data/` files being present in fresh CI clones; all automated tests use checked-in or temporary synthetic fixtures, while local eval commands explicitly accept `test_data/ground_truth.json`.
- **Re-Plan Triggers**:
  - `brew install rustup` or `cargo deny` encounters network/toolchain blockers requiring alternative installation or offline vendoring.
  - Any dependency pulls in a transitive crate incompatible with GNU AGPL-3.0.
