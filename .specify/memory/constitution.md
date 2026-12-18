# Project Constitution: `archery-image-scorer`

| Field | Value |
| :--- | :--- |
| **Project** | `archery-image-scorer` |
| **Version** | `1.0.0` |
| **Status** | Ratified |
| **Ratified Date** | `2026-12-18` |
| **Last Amended** | `2026-12-18` |
| **License** | GNU Affero General Public License v3.0 (`LICENSE`) |
| **Applicability** | All human contributors and AI coding agents operating in **LazyVim**, **Antigravity**, and **OpenCode** |

---

## Preamble & Project Mission

`archery-image-scorer` is a local, offline-first, deterministic image processing library and CLI tool that accepts one or more photographs of an archery target face containing embedded arrows and outputs the exact score of every arrow, accompanied by structured metadata and an annotated debug image overlay.

In archery scoring, a single hallucinated or misread point corrupts a scorecard, whereas an explicitly flagged uncertainty (`?`) invites fast human verification. Accordingly, this project is governed by a strict **Precision-First ("Never Guess")** mandate enforced through **Spec-Driven Development (SDD)**, **Test-Driven Development (TDD)**, and automated **Golden Dataset Evaluation**.

This Constitution is the supreme architectural and procedural authority for the repository. Whenever a feature specification, implementation plan, pull request, or agent prompt conflicts with this document, **this Constitution wins** unless formally amended under Article IX.

---

## Article I: Core Principles (Non-Negotiable Invariants)

### 1.1 Precision Over Recall ("Never Guess")
- Every non-`?` arrow score emitted by `archery-image-scorer` MUST meet a target precision of **≥ 99.0%** against verified ground truth.
- Whenever target geometry, perspective homography, arrow entry-point localization, shaft occlusion, or ring-boundary contact falls below calibrated certainty thresholds, the system **MUST emit `?`** alongside a machine-readable `abstain_reason` and optional `candidate_scores`.
- **It is strictly better to emit `?` than to guess a numeric score.**

### 1.2 Anti-Gaming & Calibration Integrity
- Developers and AI agents **MUST NEVER** lower confidence thresholds, widen geometric tolerances, suppress abstention checks, or overfit heuristics to `test_data/` merely to reduce the `?` count or inflate coverage metrics.
- Every threshold adjustment MUST be justified by out-of-sample validation data and an explicit calibration evaluation recorded in the corresponding feature's `plan.md` or evaluation report.
- Thresholds and calibration parameters MUST live in explicit, versioned configuration structures—never buried as magic numbers inside scoring logic.

### 1.3 Library-First, Offline, Deterministic Core
- All computer vision, inference, geometric rectification, line-cutter evaluation, multi-angle fusion, and scoring logic MUST reside in a **pure library crate** free of CLI argument parsing, stdout formatting, or terminal UI concerns, so future web services, REST/gRPC APIs, or mobile wrappers can embed it directly.
- Production execution MUST operate **100% offline** with zero network calls, zero telemetry, and zero external API dependencies.
- Given identical input image(s), configuration, and pinned model artifacts, the pipeline MUST produce **deterministic, reproducible outputs** across macOS, Linux, and Windows on CPU.

### 1.4 Spec-Driven & Evidence-Based Engineering
- No production code may be written without an approved `spec.md`, `plan.md`, and `tasks.md` inside `specs/<NNN>-<feature-slug>/`.
- Every algorithmic change MUST be preceded by failing tests (unit/property tests and/or golden-dataset regression tests) and verified with quantitative metrics before completion.

### 1.5 Explainable & Auditable Outputs
- Every scoring decision—especially every `?`—MUST be inspectable via structured JSON metadata (target-plane entry coordinates, confidence, boundary clearance, and `abstain_reason`) and visually verifiable via the annotated debug image overlay.

---

## Article II: Archery Domain Rules & Real-World Operating Envelope

### 2.1 Target Face Standard & Extensibility
- **Initial Scope**: World Archery (WA) **10-ring full target faces** (e.g., 122 cm outdoor, 80 cm, 60 cm, 40 cm full faces) featuring:
  - Rings `X` (inner 10), `10`, `9`, `8`, `7`, `6`, `5`, `4`, `3`, `2`, `1`, and `M` (miss outside ring `1`).
  - Point values: `X = 10` (counted separately for `x_count` and tie-breakers), `10 = 10`, `9 = 9`, ..., `1 = 1`, `M = 0`.
  - Standard color zones: Gold (`X`, `10`, `9`), Red (`8`, `7`), Blue (`6`, `5`), Black (`4`, `3`), White (`2`, `1`).
- **Extensible Architecture**: Target face definitions (ring count, normalized ring radii relative to outer scoring boundary, color bands, dividing-line stroke widths, and valid score labels) MUST be modeled as **data-driven specifications**, not hardcoded ring loops, so indoor 3-spot / Vegas / NFAA faces can be added in future specs without rewriting the core geometry engine.

### 2.2 The Line-Cutter Rule (Inner Circle Promotion)
- Under World Archery rules, if the arrow shaft **touches or breaks the outer edge of the dividing line** into a higher-scoring ring, the arrow MUST be awarded the **higher (inner) score** (including promoting `10` → `X` when touching the X-ring line).
- **Geometric Evaluation Requirement**:
  - Line-cutter evaluation MUST account for the **physical radius of the arrow shaft** on the rectified target plane (configurable shaft diameter/radius with sensible defaults and explicit uncertainty bounds), not merely an infinitely thin center point.
  - Let $r_{\text{entry}}$ be the estimated radial distance from target center to the arrow's entry-point center on the target plane, $r_{\text{shaft}}$ be the estimated shaft outer radius on the target plane, $\sigma_{\text{pos}}$ be the combined localization + homography uncertainty, and $R_k$ be the outer boundary radius of ring $k$ (including the printed dividing line edge).
  - If the uncertainty band $[r_{\text{entry}} - r_{\text{shaft}} - \sigma_{\text{pos}},\, r_{\text{entry}} - r_{\text{shaft}} + \sigma_{\text{pos}}]$ straddles a ring boundary $R_k$ such that the inner vs. outer ring cannot be determined reliably, the arrow **MUST be scored as `?`** with `abstain_reason = "ambiguous_line_cutter"` and `candidate_scores` populated (e.g., `["9", "8"]` or `["X", "10"]`).

### 2.3 Entry-Point Localization (Not Shafts, Nocks, or Shadows)
- Arrows enter the target at varying angles and cast shadows across rings. The scoring coordinate MUST be the **arrow-to-target-face entry point** projected onto the rectified 2D target plane—**never** the nock, fletching, mid-shaft midpoint, or shadow tip.

### 2.4 Arrow Ownership Scope
- Initial releases MUST detect and score **all arrows embedded in the target face** regardless of fletching color, nock style, or archer identity.
- Data structures SHOULD leave clean extension points for optional future per-archer grouping/filtering without breaking existing schemas.

### 2.5 Real-World Operating Envelope (Grounded in `test_data/`)
All target detection, rectification, and arrow localization components MUST be designed and tested against the real-world conditions present in `test_data/`:
1. **Heavily Punctured & Worn Faces**: Hundreds of prior arrow holes, torn paper/polyester fibers, and dark/yellowed inner gold patches (`10`/`X` wear).
2. **Outdoor Lighting & Harsh Shadows**: Direct sunlight, tree/frame shadows, and **arrow shaft shadows** cast across adjacent rings that mimic dark arrow shafts.
3. **Perspective Skew & Non-Planar Warping**: Angled camera viewpoints, wavy/wrinkled target faces, and edge curling around target-butt pins.
4. **Partially Cropped Outer Rings**: Photos where the outer white rings (`1` and `2`, or target corners) extend outside the camera frame while the inner rings remain visible.
5. **Tight Groupings & Angled Overlap**: Clustered arrows in the gold/red zones where shafts cross, fletchings occlude neighboring entry points, or arrows sit close to dividing lines.

---

## Article III: System Interfaces, Input Modes & Output Contracts

### 3.1 Supported Input Modes
1. **Single-Image / Batch Mode**:
   - Accept one or more independent image paths (JPEG, PNG, WebP, etc.) and score each image independently as its own target evaluation.
2. **Multi-Angle End Mode**:
   - Accept two or more photos of the **same target end** taken from different angles (`--multi-angle` or equivalent API call) and fuse detections on a shared canonical target-plane coordinate frame to resolve shaft occlusions, parallax uncertainty, and borderline line-cutters.
   - Multi-angle fusion MUST remain conservative: conflicting high-confidence observations or unresolved occlusions MUST resolve to `?` rather than averaging into a guess.
3. **Expected Arrow Count (`--expected-arrows N`)**:
   - Both single-image and multi-angle modes MUST support an optional expected arrow count `N`.
   - If the pipeline confirms $M < N$ arrows, it MUST append $N - M$ synthetic `?` arrow records with `abstain_reason = "missing_expected_arrow"` so missed/occluded arrows are never silently omitted from the total range.
   - If $M > N$ arrows are detected above threshold, the system MUST preserve all detections and flag the count mismatch in warnings/metadata (and downgrade ambiguous excess detections to `?` as appropriate per spec).

### 3.2 Structured JSON Output Contract
Every scoring output MUST conform to a **versioned JSON schema** (`schema_version`, e.g., `"1.0.0"`). At minimum, each target result MUST include:

- **Top-level Metadata**: `schema_version`, `mode` (`"single"` | `"batch"` | `"multi_angle"`), `target_face` (e.g., `"wa_10_ring_full"`), `source_images` (paths/hashes), `expected_arrows` (nullable integer).
- **Per-Arrow Records (`arrows`)**:
  - `id`: Stable deterministic identifier within the result (e.g., `1..N`, ordered deterministically).
  - `score`: `"X"` | `"10"` | `"9"` | `"8"` | `"7"` | `"6"` | `"5"` | `"4"` | `"3"` | `"2"` | `"1"` | `"M"` | `"?"`.
  - `points`: Integer `0..10` for confirmed arrows, or `null` when `score == "?"`.
  - `is_x`: Boolean (`true` only when `score == "X"`).
  - `confidence`: Calibrated score in `[0.0, 1.0]`.
  - `target_plane_xy`: Normalized `[x, y]` coordinates on the canonical rectified target plane (where `(0, 0)` is target center and `1.0` is outer ring-1 radius), or `null` if unlocalized (e.g., `missing_expected_arrow`).
  - `abstain_reason`: `null` when confirmed; otherwise a controlled enum string such as:
    - `"ambiguous_line_cutter"`
    - `"occluded_entry_point"`
    - `"low_detection_confidence"`
    - `"severe_target_distortion"`
    - `"multi_angle_conflict"`
    - `"missing_expected_arrow"`
  - `candidate_scores`: Optional ordered array of plausible scores when `score == "?"` (e.g., `["10", "9"]`), enabling accurate `min_possible_total` and `max_possible_total`.
- **Summary (`summary`)**:
  - `detected_count`: Number of physical arrow detections.
  - `confirmed_count`: Number of non-`?` arrows.
  - `uncertain_count`: Number of `?` arrows.
  - `confirmed_total`: Sum of confirmed `points`.
  - `min_possible_total`: `confirmed_total` + sum of minimum possible points for each `?` arrow (`0` if unconstrained, or minimum of `candidate_scores`).
  - `max_possible_total`: `confirmed_total` + sum of maximum possible points for each `?` arrow (`10` if unconstrained, or maximum of `candidate_scores`).
  - `x_count`: Count of confirmed `"X"` arrows.
  - `ten_count`: Count of confirmed `"X"` + `"10"` arrows.
- **Diagnostics (`warnings`)**: Non-fatal structured diagnostic strings (e.g., cropped outer rings compensated via inner rings, count mismatch).

### 3.3 Human-Readable CLI Summary & Stream Discipline
- **Stdout**: Reserved for primary output—either the clean human-readable summary table (per-arrow list sorted deterministically, `X`/`10` counts, confirmed total, and `min–max` range when `?` exists) OR machine-readable JSON when `--format json` / `--json` is requested.
- **Stderr**: Reserved strictly for progress logs, diagnostics, warnings, and errors so stdout JSON remains cleanly pipeable (`jq`, scripts).
- **Exit Codes**: Deterministic exit codes distinguishing success (`0`), invalid arguments/unreadable inputs (`2`), unrecoverable target detection failure (`3`), and unexpected internal errors (`1`). Note: Valid scoring runs that emit `?` arrows exit `0`—uncertainty is a valid domain output, not a crash.

### 3.4 Annotated Debug Image Overlay
- When requested (e.g., `--debug-image <path>` or debug output directory), the system MUST render a high-contrast visual overlay (on the rectified target image and/or source image with reprojected rings):
  1. Fitted target center and concentric ring boundaries (`X`, `10`..`1`) clearly drawn.
  2. Each localized arrow entry point marked with a crisp reticle/circle (sized to estimated shaft radius when applicable) and labeled with its `id` and `score`.
  3. **`?` arrows visually distinct** (e.g., high-visibility warning color/ring + `id:?` + candidate range or reason tag) so a human scorer can inspect and adjudicate them in seconds.

---

## Article IV: Technical Architecture & Stack Constraints

### 4.1 Rust Production Workspace
- All production library and CLI code MUST be written in **Rust** (stable toolchain, minimum supported Rust version pinned in `rust-toolchain.toml` once initialized).
- Recommended Cargo workspace layout (established in Spec `001`):
  - `crates/archery-core` (or `archery-scorer`): Pure scoring library—target face models, image preprocessing, geometry/homography, ONNX inference wrapper, line-cutter evaluator, multi-angle fusion, and debug overlay renderer.
  - `crates/archery-cli`: Thin binary crate handling CLI flags, batch/multi-angle orchestration, JSON/text formatting, and file I/O.
- Production library code (`archery-core`) **MUST NOT** call `.unwrap()`, `.expect()`, or `panic!()` on untrusted input data, image dimensions, or model outputs. All recoverable errors MUST be modeled with typed errors (`thiserror`) and propagated via `Result`.

### 4.2 Hybrid Classical CV + Local ML/DL Pipeline
- **Classical Computer Vision**: Used for target face segmentation, color/ring boundary extraction, ellipse/circle fitting, RANSAC homography/rectification, lighting normalization, and analytical line-cutter geometry.
  - **Pure-Rust CV crates (`image`, `imageproc`, `nalgebra`, etc.) are strongly preferred** to keep cross-platform builds trivial and static-friendly.
  - Introducing native C++ bindings (such as `opencv` / `opencv-rust`) is **prohibited unless** justified by a written Architecture Decision Record (ADR) inside `plan.md` proving reproducible, zero-pain CPU builds across macOS, Linux, and Windows.
- **Local ML/DL Inference**: Used for robust arrow shaft/entry-point detection and uncertainty estimation under heavy target wear, shadows, and clustering.
  - Inference MUST run locally via **ONNX Runtime (`ort`)** using exported `.onnx` model artifacts with **pinned SHA-256 checksums** and documented input/output tensor contracts.
  - **No PyTorch, TensorFlow, or Python runtime** may be required by any production binary or library crate.

### 4.3 Isolated Offline Training Boundary
- Optional Python scripts (e.g., under `training/`) are permitted **strictly for offline dataset preparation, synthetic data generation, labeling helpers, model training, calibration, and ONNX export**.
- Python scripts MUST be isolated in `training/` with their own dependency lockfile, MUST NEVER be invoked at runtime by the Rust CLI/library, and MUST NEVER touch or train on the held-out golden evaluation set.

### 4.4 Cross-Platform Desktop & Strictly CPU-Only Execution
- Target platforms: **macOS** (Apple Silicon & Intel), **Linux** (`x86_64` & `aarch64`), and **Windows** (`x86_64`).
- Execution MUST be **strictly CPU-only** in all production and test configurations (explicitly configure `ort` to use the CPU Execution Provider; do not enable CUDA, CoreML, DirectML, TensorRT, or Metal execution providers).
- All randomized algorithms (e.g., RANSAC ellipse/homography fitting) MUST use **explicit, fixed deterministic RNG seeds** (`rand_chacha` or equivalent) and canonical sorting orders so identical inputs yield **byte-identical JSON outputs** across runs and platforms.

---

## Article V: Correctness, Testing & Evaluation Gates

### 5.1 Golden Dataset Governance (`test_data/`)
- Raw photographs in `test_data/` are **immutable golden fixtures**. Agents and developers MUST NEVER overwrite, crop, re-encode, or delete raw files in `test_data/`.
- `test_data/` MUST be paired with a versioned, human-verified **ground-truth manifest** (e.g., `eval/ground_truth.json`) recording per-image arrow counts, confirmed scores (including `X` vs `10`), known genuine edge-case ambiguities, and split designation (`eval_holdout` vs. `dev_validation`).
- **Strict Split Hygiene**: Images designated as `eval_holdout` in `test_data/` MUST NEVER be used for ML training, augmentation tuning, or rule-threshold fitting.

### 5.2 Quantitative Acceptance & Regression Gates
Every pipeline change MUST run the automated evaluation suite and report:
1. **Non-`?` Precision**: $\frac{\text{Correct non-}?\text{ calls}}{\text{Total non-}?\text{ calls}} \ge 99.0\%$ (hard target; any false-confident error on a clear arrow is a P0 defect).
2. **Abstention (`?`) Rate & Calibration**: Tracked per release so precision gains are real and `?` rate trends downward only through genuine algorithmic/model improvements—never threshold lowering.
3. **Line-Cutter Accuracy**: Dedicated unit + synthetic + real-photo tests verifying inner-circle promotion when touching the line and `?` abstention when within $\pm\sigma_{\text{pos}}$ of a boundary.
4. **Determinism Check**: Running the scorer twice on the same input yields identical JSON output (excluding optional non-deterministic timestamps if any—timestamps SHOULD be omitted by default).

### 5.3 Mandatory Code Quality & Verification Gates
Once the Rust workspace is initialized, no task or PR is complete until ALL of the following pass cleanly:
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo test --workspace` (unit, property, integration, and CLI contract tests)
4. Golden dataset evaluation benchmark against `test_data/` ground truth (no precision regression below threshold)
5. Visual inspection of generated debug image overlays for any changed CV/scoring stage

---

## Article VI: Spec-Driven Development (SDD) Lifecycle

All non-trivial work follows a strict **5-phase gated lifecycle**:

### Phase 1: Specify (`specs/<NNN>-<feature-slug>/spec.md`)
- Author a clear, implementation-agnostic specification using `.specify/templates/spec-template.md`.
- Define user scenarios, Given/When/Then acceptance criteria, archery domain edge cases, abstention triggers (`?`), and I/O contracts.
- Mark unresolved requirements explicitly as `[NEEDS CLARIFICATION: <question>]`. **Never guess or silently invent ambiguous requirements.** All `[NEEDS CLARIFICATION]` items MUST be resolved with the user before advancing to Phase 2.

### Phase 2: Plan (`specs/<NNN>-<feature-slug>/plan.md`)
- Author a technical design using `.specify/templates/plan-template.md`.
- MUST include a **Constitution Compliance Check** verifying adherence to Articles I–VII (precision-first, CPU-only determinism, AGPL-3.0 dependency audit, Rust library/CLI separation, no unapproved native deps).
- Define module boundaries, data structures, fixed RNG seeds, ONNX tensor contracts (if applicable), and evaluation methodology.

### Phase 3: Tasks (`specs/<NNN>-<feature-slug>/tasks.md`)
- Break the plan into small, verifiable, dependency-ordered tasks using `.specify/templates/tasks-template.md`.
- Explicitly tag parallelizable tasks `[P]`, test-first tasks `[TDD]`, and benchmark tasks `[EVAL]`.

### Phase 4: Implement (TDD / Eval-First)
- **Red**: Write failing unit tests, contract tests, or golden evaluation assertions FIRST and observe them fail for the expected reason.
- **Green**: Implement the minimal, clean Rust code satisfying the tests and spec.
- **Refactor**: Eliminate duplication, sharpen error handling, and keep functions small and cohesive without altering behavior.
- **Anti-Scope-Creep Rule**: Do not edit unrelated modules or implement unrequested features during a spec's execution.

### Phase 5: Verify & Review
- Execute all Article V gates (`fmt`, `clippy`, `test`, golden eval, debug overlay check).
- Confirm `specs/<NNN>-<feature-slug>/tasks.md` accurately reflects completed status before committing or merging.

---

## Article VII: Git Workflow, Licensing & Dependency Hygiene

### 7.1 Branching & Commits
- Develop each spec on a dedicated feature branch named `<NNN>-<feature-slug>` (e.g., `001-workspace-and-golden-dataset`, `002-wa-target-geometry`).
- Use **Conventional Commits**:
  - `spec(<scope>): ...` — adding or updating specs, plans, or tasks
  - `test(<scope>): ...` — adding failing/regression tests or eval fixtures
  - `feat(<scope>): ...` — implementing production features
  - `fix(<scope>): ...` — bug fixes (with regression test)
  - `perf(<scope>): ...`, `refactor(<scope>): ...`, `docs(<scope>): ...`, `chore(<scope>): ...`
- Keep commits atomic and reviewable; never bundle unrelated formatting sweeps with behavioral changes.

### 7.2 AGPL-3.0 License & Dependency Hygiene
- This project is licensed under **GNU AGPL-3.0** ([LICENSE](../../LICENSE)).
- Every Rust crate, native dependency, pre-trained ML weight file, and external dataset MUST be audited for license compatibility with AGPL-3.0 before adoption:
  - **Permitted**: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, MPL-2.0, LGPL-2.1/3.0, GPL-3.0, AGPL-3.0, CC0 / CC-BY-4.0 (verify weight/dataset terms).
  - **Prohibited without explicit maintainer approval**: Proprietary blobs, non-commercial-only weights (`CC-BY-NC`), GPL-2.0-only crates (incompatible with AGPL-3.0), or crates with unknown/missing licenses.
- Once `Cargo.toml` exists, enforce automated license and security auditing via `cargo-deny` (`deny.toml`) in CI and pre-merge checks.
- Keep binary assets and large `.onnx` weights out of raw Git history where appropriate (document artifact provenance, SHA-256, and download/LFS mechanism cleanly).

---

## Article VIII: Cross-Tool & Multi-Agent Protocol (LazyVim, Antigravity, OpenCode)

To keep development seamless across **LazyVim**, **Antigravity**, and **OpenCode**:

1. **Canonical Discovery Map**:
   - `.specify/memory/constitution.md` — **Canonical source of truth** (this file).
   - `AGENTS.md` — Concise repository-root operational entrypoint auto-discovered by Antigravity, OpenCode, and Neovim/LazyVim AI plugins.
   - `.specify/templates/` — Standard SDD templates (`spec-template.md`, `plan-template.md`, `tasks-template.md`).
   - `specs/<NNN>-<feature-slug>/` — Active and completed feature specifications, plans, and task checklists.
2. **Mandatory Agent Conduct**:
   - Read `AGENTS.md` and `.specify/memory/constitution.md` before proposing architectures, authoring specs, or editing code.
   - Never fabricate test results, benchmark accuracy numbers, or file paths not directly observed.
   - Never weaken assertions, skip failing tests, or lower `?` thresholds to turn a red check green.
   - Prefer clean, minimal diffs and standard Rust formatting (`rustfmt`) so changes are effortless to inspect in LazyVim buffers, git diffs, and terminal tools.
   - Never modify `LICENSE` or raw images in `test_data/`.

---

## Article IX: Governance, Versioning & Amendment Process

### 9.1 Versioning Policy
This Constitution uses Semantic Versioning (`MAJOR.MINOR.PATCH`):
- **MAJOR**: Breaking changes to non-negotiable invariants (e.g., weakening precision-first, changing license, dropping offline CPU-only guarantee).
- **MINOR**: New articles, new input/output contract fields, or expanded archery domain scope (e.g., adding 3-spot indoor faces).
- **PATCH**: Clarifications, typo fixes, or tooling guidance that do not alter normative rules.

### 9.2 Amendment Procedure
1. Propose amendments explicitly in a dedicated commit or PR (`docs(constitution): ...`) explaining the rationale and impact on active `specs/`.
2. Update the version number, `Last Amended` date, and **Amendment Log** below.
3. Synchronize `AGENTS.md` and `.specify/templates/` in the same commit so no tool operates on stale instructions.

### 9.3 Amendment Log

| Version | Date | Author | Summary of Changes |
| :--- | :--- | :--- | :--- |
| `1.0.0` | `2026-12-18` | Maintainer + AI Architect | Initial ratification of project constitution for `archery-image-scorer`. |
