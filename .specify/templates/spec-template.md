# Feature Specification: <Feature Title>

| Field | Value |
| :--- | :--- |
| **Spec ID** | `<NNN>-<feature-slug>` |
| **Branch** | `<NNN>-<feature-slug>` |
| **Status** | `Draft` \| `Clarification Needed` \| `Approved` \| `Implemented` |
| **Constitution Version** | `1.0.0` |
| **Created** | `YYYY-MM-DD` |
| **Updated** | `YYYY-MM-DD` |

---

## 1. Summary & Goal

<!-- Concise statement of what problem this feature solves, why it is needed, and how it fits into archery-image-scorer. Do NOT prescribe implementation details here. -->

---

## 2. User Scenarios & Acceptance Criteria

<!-- Write concrete, testable Given/When/Then scenarios covering single-image, batch, multi-angle, and --expected-arrows N where applicable. -->

### Scenario 1: <Primary Happy Path>
- **Given**:
- **When**:
- **Then**:

### Scenario 2: <Line-Cutter / Boundary Case>
- **Given**:
- **When**:
- **Then**:

### Scenario 3: <Uncertainty / Abstention (`?`) Case>
- **Given**:
- **When**:
- **Then**:

---

## 3. Archery Domain & Real-World Edge Cases

<!-- Explicitly state how this feature behaves under real-world conditions observed in test_data/: -->
- **Target Face(s) Covered**: (e.g., `wa_10_ring_full`, extensible schema impact)
- **Line-Cutter Rule Handling**: (How inner-circle promotion and shaft-radius + $\sigma_{\text{pos}}$ uncertainty apply)
- **Entry-Point vs. Shaft/Shadow Distinction**:
- **Real-World Stress Conditions**:
  - [ ] Heavily punctured / torn target faces (especially gold `10`/`X` wear)
  - [ ] Harsh outdoor shadows & arrow shaft shadows
  - [ ] Perspective skew, wavy/wrinkled face, and edge curling
  - [ ] Partially cropped outer white rings (`1`/`2`)
  - [ ] Tight arrow groupings & overlapping shafts/fletchings

---

## 4. Abstention (`?`) & Precision Requirements

- **Precision Mandate**: Non-`?` precision target remains **≥ 99.0%**.
- **Required `?` Triggers**: List exact conditions under which this feature MUST emit `?`:
  - `ambiguous_line_cutter`:
  - `occluded_entry_point`:
  - `low_detection_confidence`:
  - `severe_target_distortion`:
  - `multi_angle_conflict`:
  - `missing_expected_arrow`:
- **`--expected-arrows N` Behavior**: (Specify exact padding/warning behavior when $M < N$ or $M > N$.)

---

## 5. I/O & Debug Overlay Contracts

- **Input Contract**: (CLI flags, library API input types, supported image formats)
- **JSON Output Contract**: (Any additions/guarantees for `schema_version`, per-arrow fields, `summary`, `warnings`)
- **Human-Readable CLI Summary**: (Stdout format vs stderr diagnostics, deterministic exit codes)
- **Annotated Debug Image Overlay**: (What visual elements, colors, labels, and `?` highlights must be rendered)

---

## 6. Cross-Platform CPU Determinism Requirements

- Must execute **100% offline** and **strictly CPU-only** on macOS, Linux, and Windows.
- Repeated runs on identical input(s) and config MUST produce **byte-identical JSON output**.

---

## 7. Out of Scope

<!-- Explicitly list what this spec does NOT cover to prevent scope creep. -->

---

## 8. `[NEEDS CLARIFICATION]` Tracker

<!-- List every unresolved question blocking Phase 2 (Plan). Remove/resolve all items before marking Status = Approved. -->

- None (or list `[NEEDS CLARIFICATION: ...]`).
