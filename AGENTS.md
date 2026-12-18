# `archery-image-scorer` — Agent & SDD Instructions

> **Mandatory First Read**: Before planning, authoring specs, or editing code, read the canonical Project Constitution at [`.specify/memory/constitution.md`](.specify/memory/constitution.md). If anything here appears ambiguous or conflicts with the Constitution, **the Constitution wins**.

This repository uses **Spec-Driven Development (SDD)** across **Antigravity**, **OpenCode**, and **LazyVim**.

---

## Non-Negotiable Invariants

1. **Precision Over Recall ("Never Guess")**: Target **≥ 99.0%** precision on non-`?` calls. When target geometry, entry-point localization, occlusion, or line-cutter contact is uncertain, **emit `?`** with an `abstain_reason`. **NEVER** lower confidence thresholds or overfit heuristics to `test_data/` just to reduce `?` count.
2. **Line-Cutter Rule**: Under World Archery rules, an arrow touching/breaking a ring boundary counts as the **inner (higher-value) circle** (including `X` on the X-ring line). Evaluate using physical shaft radius + positional uncertainty on the rectified target plane; emit `?` if the uncertainty band straddles the line.
3. **Entry-Point Localization**: Score the **arrow-to-target-face entry point** on the rectified target plane—never nocks, fletchings, mid-shafts, or shadows.
4. **Rust Library-First, Offline, CPU-Only**:
   - All production logic lives in a pure Rust library crate; the CLI is a thin wrapper.
   - Hybrid pipeline: classical CV (pure Rust preferred; native OpenCV prohibited without an approved ADR in `plan.md`) + local ML via ONNX Runtime (`ort`) using **CPU Execution Provider only**.
   - **Zero runtime Python**, zero network calls, zero telemetry. Optional Python scripts strictly for offline training/labeling under `training/`.
   - Deterministic execution: fixed RNG seeds (e.g., RANSAC) and canonical ordering for byte-identical outputs across macOS, Linux, and Windows.
5. **No `.unwrap()` / `.expect()` in Production Library Code**: Use typed `Result` errors (`thiserror`).
6. **Immutability & License Hygiene**: **NEVER** modify raw photos in `test_data/` or `LICENSE` (**GNU AGPL-3.0**). All crates, native deps, datasets, and weights must be AGPL-3.0 compatible (no proprietary or `CC-BY-NC` weights without explicit maintainer approval).

---

## Repository Map

```text
archery-image-scorer/
├── AGENTS.md                         # This cross-tool operational entrypoint
├── LICENSE                           # GNU AGPL-3.0 (do not modify)
├── .specify/
│   ├── memory/constitution.md        # Canonical Project Constitution (read first)
│   └── templates/                    # spec-template.md, plan-template.md, tasks-template.md
├── specs/
│   ├── README.md                     # Feature spec index & starter roadmap
│   └── <NNN>-<feature-slug>/         # spec.md, plan.md, tasks.md per feature
├── test_data/                        # Immutable real outdoor WA target photos (golden fixtures)
├── crates/                           # (Planned in Spec 001) archery-core + archery-cli
├── eval/                             # (Planned in Spec 001) ground_truth.json & regression harness
└── training/                         # (Optional) Isolated offline Python ML training/export scripts
```

---

## Spec-Driven Workflow (Gated)

Work proceeds on feature branches named `<NNN>-<feature-slug>` using **Conventional Commits** (`spec:`, `test:`, `feat:`, `fix:`, `refactor:`, `docs:`, `chore:`):

1. **Specify** (`specs/<NNN>-<slug>/spec.md`): Use `.specify/templates/spec-template.md`. Mark unknowns `[NEEDS CLARIFICATION: ...]`; resolve with the user before planning.
2. **Plan** (`specs/<NNN>-<slug>/plan.md`): Use `.specify/templates/plan-template.md`. Must pass the **Constitution Compliance Check**.
3. **Tasks** (`specs/<NNN>-<slug>/tasks.md`): Use `.specify/templates/tasks-template.md` (`[P]` parallel, `[TDD]` test-first, `[EVAL]` benchmark).
4. **Implement (TDD / Eval-First)**: Write failing tests/eval assertions **first** (Red), implement minimal clean Rust code (Green), then refactor cleanly without scope creep.
5. **Verify**: Run all quality and evaluation gates before marking tasks done.

---

## Standard Verification Commands

> *Note: Once the Rust Cargo workspace is initialized (Spec `001`), every code change MUST pass all gates below before completion:*

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo deny check                      # AGPL-3.0 license & advisory audit (once configured)
# Plus the golden-dataset precision/abstention/determinism evaluation benchmark against test_data/
```

---

## Tool-Specific Compatibility Notes

- **Antigravity**: Automatically discovers root `AGENTS.md` and `.specify/`. Keep plans, specs, and diffs aligned with `.specify/memory/constitution.md`.
- **OpenCode**: Reads `AGENTS.md` at repository root automatically for session context and verification conventions.
- **LazyVim / Neovim**: Standard Cargo/rustfmt layouts, deterministic CLI exit codes, and clean atomic diffs work smoothly with `rustaceanvim`, `conform.nvim`, `neotest`, and AI coding plugins configured to read `AGENTS.md`.
