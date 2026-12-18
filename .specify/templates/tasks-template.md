# Task Breakdown: <Feature Title>

| Field | Value |
| :--- | :--- |
| **Spec ID** | `<NNN>-<feature-slug>` |
| **Plan Link** | [`plan.md`](./plan.md) |
| **Branch** | `<NNN>-<feature-slug>` |
| **Updated** | `YYYY-MM-DD` |

**Legend**:
- `[P]` — Can execute in parallel with sibling `[P]` tasks in the same phase
- `[TDD]` — Test-first task (must be written and observed failing before implementing production code)
- `[EVAL]` — Golden dataset / calibration benchmark task

---

## Phase 1: Setup, Fixtures & Ground Truth
- [ ] `T001` Verify branch `<NNN>-<feature-slug>` and confirm `test_data/` raw files are untouched
- [ ] `T002` `[P]` Add or verify synthetic geometry fixtures / golden ground-truth entries needed for this spec

## Phase 2: Failing Tests & Contracts (Red — Must Fail First)
- [ ] `T003` `[TDD]` `[P]` Write failing unit/property tests for core domain invariants (line-cutter / uncertainty / determinism)
- [ ] `T004` `[TDD]` `[P]` Write failing integration/CLI contract tests (JSON schema, stdout/stderr, exit codes)
- [ ] `T005` `[EVAL]` Capture baseline golden-dataset precision and `?` abstention metrics before code changes

## Phase 3: Core Library Implementation (`archery-core` — Green)
- [ ] `T006` Implement typed error variants (`thiserror`) and data/config structs
- [ ] `T007` Implement core CV / inference / geometry / scoring logic with fixed deterministic seeds
- [ ] `T008` Verify `T003` unit/property tests pass without lowering `?` precision thresholds

## Phase 4: CLI Wrapper & Annotated Debug Overlay
- [ ] `T009` Wire CLI flags, JSON/summary formatting, and exit codes in `archery-cli`
- [ ] `T010` Implement/update annotated debug image overlay (rings, entry points, `?` highlights)
- [ ] `T011` Verify `T004` CLI contract tests pass

## Phase 5: Verification & Quality Gates (Mandatory)
- [ ] `T012` Run `cargo fmt --all -- --check`
- [ ] `T013` Run `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [ ] `T014` Run `cargo test --workspace` (all unit, integration, determinism tests passing)
- [ ] `T015` `[EVAL]` Run golden-dataset evaluation benchmark; verify non-`?` precision ≥ 99.0% and zero regressions
- [ ] `T016` Run `cargo deny check` (if configured) to verify AGPL-3.0 license compliance
- [ ] `T017` Visually inspect generated debug image overlays and confirm no unintended changes to `LICENSE` or `test_data/`
