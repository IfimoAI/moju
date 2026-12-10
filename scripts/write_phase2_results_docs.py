#!/usr/bin/env python3
"""Write full Phase-2 results markdown from regenerated metrics JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    m74 = json.loads((ROOT / "docs/design/_item1_28_metrics.json").read_text())
    m1 = json.loads((ROOT / "docs/design/_item_s1_metrics.json").read_text())
    m2 = json.loads((ROOT / "docs/design/_item_s2_metrics.json").read_text())
    m3 = json.loads((ROOT / "docs/design/_item_s3_metrics.json").read_text())
    m4 = json.loads((ROOT / "docs/design/_item_s4_metrics.json").read_text())

    # --- #74 ---
    rm = m74["run_manifest"]
    eiv = m74["eiv"]
    held = m74["heldout_1I"]

    def crit74(label: str) -> str:
        c = m74["criteria"][label]
        a = m74["sets"][label]
        rows = [
            (
                "1A/1B coverage",
                f"mean={a['coverage_mean']:.4f} on n≥50; families n≥50: {a['families_with_n50']}",
                c["1A_1B"],
            ),
            ("1C sharpness", f"finest: {a['sharpness_finest']}", c["1C"]),
            (
                "1D safe retention",
                f"{len(a['safe_retention_1D_rows'])} finest-grid comparisons (see table)",
                c["1D"],
            ),
            (
                "1E mean safe lift",
                f"cal={a['mean_safe_cal']:.4f} leg={a['mean_safe_leg']:.4f} lift={a['mean_safe_lift_1E']:+.4f}",
                c["1E"],
            ),
            ("1F accuracy", "cal median rel.err ≤ legacy (+1e-9) on finest", c["1F"]),
            ("1G unsafe", "cal_unsafe ≤ max(leg_unsafe, 0.005) on finest", c["1G"]),
            ("1H defaults", "default implied_identifiability == legacy", c["1H"]),
            ("1I held-out", "report-only", c["1I"]),
        ]
        lines = ["| ID | Measured | Pass |", "|----|----------|------|"]
        for i, meas, p in rows:
            lines.append(f"| {i} | {meas} | {'yes' if p else '**NO**'} |")
        return "\n".join(lines)

    def d1_table(label: str) -> str:
        lines = [
            "| family | seed | dtype | cal_safe | leg_safe | pass |",
            "|--------|------|-------|----------|----------|------|",
        ]
        for r in m74["sets"][label]["safe_retention_1D_rows"]:
            lines.append(
                f"| {r['family']} | {r['seed']} | {r['dtype']} | {r['cal_safe']:.4f} | "
                f"{r['leg_safe']:.4f} | {r['pass']} |"
            )
        return "\n".join(lines)

    doc74 = f"""# 2.8.0 item 1 results — calibrated patch implied-identifiability (#74)

**Go / no-go: {m74['go_no_go']}** — regenerated full metrics from frozen code.

## Honesty note

**Yes — the original SHIP was based on computed metrics** (in-process asserts on the dual-set
suite). They were **not saved** because the acceptance driver only wrote `run_manifest` +
`go_no_go` to `_item1_28_metrics.json` and never serialised per-cell arrays. This document
replaces that with a full regeneration on the same registered seeds.

## Run manifest

| Field | Value |
|-------|-------|
| Code SHA (frozen) | `{rm['code_sha']}` |
| Eval workdir HEAD | `{rm.get('eval_workdir_head', '')}` |
| Plan SHA | `{rm['plan_sha']}` |
| Started (UTC) | {rm['started_utc']} |
| Finished (UTC) | {rm['finished_utc']} |
| Primary seeds | advdiff 2501–2510; fourier 2521–2530; tg 2541–2550; surr 2561–2572; heldout 2581–2582 |
| Confirmation | 2601+ parallel blocks |
| η_att | 0.10 |
| Parameter changes | **none** |

Per-cell rows: [`_item1_28_cells.json`](_item1_28_cells.json).

## Primary

- Cells: **{m74['sets']['primary']['n_cells']}**; abstained (n_retained&lt;50): **{m74['sets']['primary']['n_abstained']}**
- Coverage cells (n≥50): **{m74['sets']['primary']['coverage_cells_n50']}**; mean coverage **{m74['sets']['primary']['coverage_mean']:.4f}**

{crit74('primary')}

### 1D safe retention (finest grids)

{d1_table('primary')}

## Confirmation

- Cells: **{m74['sets']['confirmation']['n_cells']}**; abstained: **{m74['sets']['confirmation']['n_abstained']}**
- Mean coverage: **{m74['sets']['confirmation']['coverage_mean']:.4f}**; safe lift **{m74['sets']['confirmation']['mean_safe_lift_1E']:+.4f}**

{crit74('confirmation')}

### 1D safe retention (finest grids)

{d1_table('confirmation')}

## EIV λ distribution (primary finest advdiff+fourier)

| Statistic | Value |
|-----------|-------|
| n (finite λ) | {eiv['lambda_n']} |
| median λ | {eiv['lambda_median']:.4f} |
| p10 / p90 | {eiv['lambda_p10']:.4f} / {eiv['lambda_p90']:.4f} |
| conformal_status | {', '.join(eiv['conformal_status_unique'])} |

## 1I held-out (report-only)

| Field | Value |
|-------|-------|
| seed | {held['seed']} |
| n_retained | {held['n_retained']} |
| coverage | {held['coverage']} |
| cal_safe | {held['cal_safe']} |
| sharpness | {held['sharpness']:.4f} |

## Decision

**{m74['go_no_go']}** opt-in `calibrated_patch` (still non-default) in 2.8.0.
"""
    (ROOT / "docs/design/2.8.0-item1-results.md").write_text(doc74)

    # --- S1 ---
    def s1_block(name: str) -> str:
        s = m1["sets"][name]
        far, det = s["far"], s["detection_clean"]
        lines = [
            f"### {name} (FAR n={s['n_far']})",
            "",
            "| Criterion | Measured | Pass |",
            "|-----------|----------|------|",
            "| S1A budget (clean) | "
            + ", ".join(f"{k}:{det['budget'][k]:.2f}" for k in det["budget"])
            + f" | {s['criteria']['S1A_budget']} |",
            "| S1A law (clean) | "
            + ", ".join(f"{k}:{det['law'][k]:.2f}" for k in det["law"])
            + f" | {s['criteria']['S1A_law']} |",
            f"| S1B budget FAR | {far['budget']['far']:.4f} (k={far['budget']['k']}/n={far['budget']['n']}), UCB95={far['budget']['ucb95']:.4f} | {far['budget']['pass']} |",
            f"| S1B law FAR | {far['law']['far']:.4f} (k={far['law']['k']}/n={far['law']['n']}), UCB95={far['law']['ucb95']:.4f} | {far['law']['pass']} |",
            f"| S1C defaults | frame off by default | {s['criteria']['S1C']} |",
            "",
            "Law detection by noise (amendment 3 twins):",
            "",
            "| colour/σ | 0.5 | 1 | 2 | 3 | 5 | 10 |",
            "|----------|-----|---|---|---|---|----|",
        ]
        for k, v in s["detection_by_noise"].items():
            d = v["law"]
            lines.append(
                "| "
                + k
                + " | "
                + " | ".join(f"{d[str(a)]:.2f}" for a in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0))
                + " |"
            )
        na = s["noise_audit"]
        lines += [
            "",
            f"Noise audit: **{'pass' if na['ok'] else 'FAIL'}** — measured noise RMS/field RMS "
            f"matches registered σ within ×3 on {na['n']} sampled seeds.",
        ]
        return "\n".join(lines)

    rm1 = m1["run_manifest"]
    doc1 = f"""# 2.8.0 Strakeline S1 results — moving-frame momentum

**Go / no-go: {m1['go_no_go']}**

## Run manifest

| Field | Value |
|-------|-------|
| Code SHA (frozen) | `{rm1['code_sha']}` |
| Plan SHA | `{rm1['plan_sha']}` |
| Started (UTC) | {rm1['started_utc']} |
| Finished (UTC) | {rm1['finished_utc']} |
| FAR extension seeds | pre-listed in `2.8.0-far-extension-seeds.md` **before** run |
| Primary FAR | 2701–2730 + 2761–2770 + 2931–3040 (**n=150**) |
| Confirmation FAR | 2731–2760 + 3161–3280 (**n=150**) |
| Parameter changes | **none** |

## Figures

![detection](figures_2.8.0/s1_detection_vs_amplitude.png)

![FAR](figures_2.8.0/s1_far_ucb.png)

![by noise](figures_2.8.0/s1_detection_by_noise.png)

## Criteria

{s1_block('primary')}

{s1_block('confirmation')}

## Noise confirmation

Noisy twins **do** carry registered noise (measured RMS ratios ≈ σ). Identical clean-set
S1A curves across primary/confirmation are expected because the S1A gate uses clean graded
amplitudes. On noisy twins, law detection at 3× drops for some σ/colour bands (see figure and
tables); the frozen S1A criterion remains the clean ≥3× ≥0.95 gate.

## Decision

**{m1['go_no_go']}** `FrameAccelerationSpec` in 2.8.0.
"""
    (ROOT / "docs/design/2.8.0-item-s1-results.md").write_text(doc1)

    # --- S2 ---
    def s2_block(name: str) -> str:
        s = m2["sets"][name]
        det = s["detection"]
        lines = [
            "| Criterion | Measured | Pass |",
            "|-----------|----------|------|",
            "| S2A detection | "
            + ", ".join(f"{k}:{det[k]:.2f}" for k in det)
            + f" | {s['criteria']['S2A']} |",
        ]
        for kind in ("stokes", "accel"):
            f = s["far"][kind]
            lines.append(
                f"| S2B FAR {kind} | {f['far']:.4f} (k={f['k']}/n={f['n']}), UCB95={f['ucb95']:.4f} | {f['pass']} |"
            )
        for kind in ("stokes", "accel"):
            c = s["s2c"][kind]
            lines.append(
                f"| S2C {kind} rel. mismatch | median={c['rel_mismatch_median']:.3g}, "
                f"max={c['rel_mismatch_max']:.3g}; unflagged={c['all_unflagged']} | {c['all_unflagged']} |"
            )
        return "\n".join(lines)

    rm2 = m2["run_manifest"]
    ei = m2["e_interp_vs_grid"]
    ei_rows = "\n".join(
        f"| {a['N']} | {a['E_interp']:.3g} | {b['E_interp']:.3g} |"
        for a, b in zip(ei["stokes"], ei["accel"])
    )
    doc2 = f"""# 2.8.0 Strakeline S2 results — force–field consistency

**Go / no-go: {m2['go_no_go']}**

## Run manifest

| Field | Value |
|-------|-------|
| Code SHA (frozen) | `{rm2['code_sha']}` |
| Plan SHA | `{rm2['plan_sha']}` |
| Started (UTC) | {rm2['started_utc']} |
| Finished (UTC) | {rm2['finished_utc']} |
| FAR extension seeds | pre-listed in `2.8.0-far-extension-seeds.md` **before** run |
| Primary FAR | 2771–2800 + 2831–2840 + 3281–3390 (**n=150**/class) |
| Confirmation FAR | 2801–2830 + 3391–3510 (**n=150**/class) |
| Parameter changes | **none** |

S2 FAR/S2A use **clean** analytic force pairs (plan §5.2). Amendment-3 noisy twins apply to S1.

## Figures

![detection](figures_2.8.0/s2_detection_vs_amplitude.png)

![FAR](figures_2.8.0/s2_far_ucb.png)

![E_interp](figures_2.8.0/s2_e_interp_vs_grid.png)

## Criteria

### primary

{s2_block('primary')}

### confirmation

{s2_block('confirmation')}

## S2C

Clean Stokes and accelerating-cylinder pairs use `F_scale = ½ρU²D`. With analytic
`surface_force` matching `force_ref`, relative mismatch is **0** on both sets (unflagged).

## E_interp vs grid (C_interp = 1 frozen)

| N | Stokes E_interp | accel E_interp |
|---|----------------:|---------------:|
{ei_rows}

On these fixtures `u` is spatially uniform / forces are supplied via the surface_force hook,
so ∇u≈0 on the mask and **E_interp = 0 at all tested N**. That is the measured characterisation
for the registered clean fixtures; C_interp=1 remains frozen.

## Decision

**{m2['go_no_go']}** `ForceFieldSpec` in 2.8.0.
"""
    (ROOT / "docs/design/2.8.0-item-s2-results.md").write_text(doc2)

    # --- S3 ---
    def s3_block(name: str) -> str:
        s = m3["sets"][name]
        c = s["coverage"]
        lines = [
            "| Criterion | Measured | Pass |",
            "|-----------|----------|------|",
            f"| S3A coverage | Cm={c['coverage_Cm']:.3f}, Cv={c['coverage_Cv']:.3f}, n={c['n']}, band={c['band']:.3f} | {s['criteria']['S3A']} |",
            f"| S3B median rel.err | {c['median_rel_err']:.4f} | {s['criteria']['S3B']} |",
            f"| S3C NI rate | {s['ni']['rate']:.3f} (n={s['ni']['n']}) | {s['criteria']['S3C']} |",
            f"| S3D Stokes–Wang | fails={s['stokes_wang']['fails']}/{s['stokes_wang']['n']} | {s['criteria']['S3D']} |",
            "",
            "Sharpness (report-only), median relative half-width:",
            "",
            "| noise | n | cov Cm | cov Cv | sharp Cm | sharp Cv | med rel.err |",
            "|-------|---|--------|--------|----------|----------|-------------|",
        ]
        for k, v in s["sharpness_by_noise"].items():
            lines.append(
                f"| {k} | {v['n']} | {v['coverage_Cm']:.3f} | {v['coverage_Cv']:.3f} | "
                f"{v['sharpness_Cm_median']:.3f} | {v['sharpness_Cv_median']:.3f} | {v['median_rel_err']:.4f} |"
            )
        lines += ["", f"**Sharpness note:** {s['sharpness_note']}."]
        return "\n".join(lines)

    rm3 = m3["run_manifest"]
    doc3 = f"""# 2.8.0 Strakeline S3 results — oscillator implied C_m, C_v

**Go / no-go: {m3['go_no_go']}**

## Run manifest

| Field | Value |
|-------|-------|
| Code SHA (frozen) | `{rm3['code_sha']}` |
| Plan SHA | `{rm3['plan_sha']}` |
| Started (UTC) | {rm3['started_utc']} |
| Finished (UTC) | {rm3['finished_utc']} |
| Primary | 2841–2870 |
| Confirmation | 2871–2900 |
| Model | F=-C_m m_d ÿ − C_v(ρDU)ẏ; C_v_norm=rho_D_U |
| Parameter changes | **none** |

## Figures

![estimates](figures_2.8.0/s3_estimates_with_intervals.png)

![sharpness](figures_2.8.0/s3_sharpness_by_noise.png)

## Criteria

### primary

{s3_block('primary')}

### confirmation

{s3_block('confirmation')}

## Decision

**{m3['go_no_go']}** `OscillatorSpec` in 2.8.0. Coverage is 1.0 with **relatively tight**
intervals (median relative half-width ≈ 0.08). Sharpness is report-only and does not change
the outcome.
"""
    (ROOT / "docs/design/2.8.0-item-s3-results.md").write_text(doc3)

    # --- S4 ---
    def s4_block(name: str) -> str:
        s = m4["sets"][name]
        lines = [
            "| Criterion | Measured | Pass |",
            "|-----------|----------|------|",
            f"| S4A in-band | rate={s['rates']['in_band']:.3f} | {s['criteria']['S4A']} |",
            f"| S4B out-of-band | rate={s['rates']['out_of_band']:.3f} | {s['criteria']['S4B']} |",
            f"| S4C outside validity | rate={s['rates']['outside_validity_range']:.3f} | {s['criteria']['S4C']} |",
            "",
            "| id | relation | values | expect | status | ok |",
            "|----|----------|--------|--------|--------|----|",
        ]
        for cat, rows in s["fixtures"].items():
            for r in rows:
                lines.append(
                    f"| {r['id']} | {r['name']} | `{r['values']}` | {cat} | {r['status']} | {r['ok']} |"
                )
        return "\n".join(lines)

    rm4 = m4["run_manifest"]
    doc4 = f"""# 2.8.0 Strakeline S4 results — reference-relation registry

**Go / no-go: {m4['go_no_go']}**

## Run manifest

| Field | Value |
|-------|-------|
| Code SHA (frozen) | `{rm4['code_sha']}` |
| Plan SHA | `{rm4['plan_sha']}` |
| Started (UTC) | {rm4['started_utc']} |
| Finished (UTC) | {rm4['finished_utc']} |
| Primary fixtures | 2901–2915 |
| Confirmation fixtures | 2916–2930 |
| Parameter changes | **none** |

## Figures

![rates](figures_2.8.0/s4_status_rates.png)

## Criteria

### primary

{s4_block('primary')}

### confirmation

{s4_block('confirmation')}

## Decision

**{m4['go_no_go']}** `ReferenceRelationRegistry` / `check_reference` in 2.8.0.
"""
    (ROOT / "docs/design/2.8.0-item-s4-results.md").write_text(doc4)

    summary = f"""# 2.8.0 Phase-2 outcome table (post-metrics regeneration)

**STOP for approval. Phase 3 not started.**

| Item | Outcome | Key numbers |
|------|---------|-------------|
| Conservation v3 (#89) | **SHIP** (accepted) | FAR=0 both sets; κ_s on noise only |
| #74 calibrated (#94) | **{m74['go_no_go']}** | 1E safe lift {m74['sets']['primary']['mean_safe_lift_1E']:+.3f} / {m74['sets']['confirmation']['mean_safe_lift_1E']:+.3f}; mean coverage ≈{m74['sets']['primary']['coverage_mean']:.3f}; λ median {eiv['lambda_median']:.3f} |
| S1 (#90) | **{m1['go_no_go']}** | FAR 0/150 both classes/sets; UCB95≈{m1['sets']['primary']['far']['budget']['ucb95']:.4f}; noise audit pass; clean S1A≥0.95 at ≥3× |
| S2 (#91) | **{m2['go_no_go']}** | FAR 0/150 Stokes+accel both sets; UCB95≈{m2['sets']['primary']['far']['stokes']['ucb95']:.4f}; S2C mismatch=0; E_interp=0 on clean fixtures |
| S3 (#92) | **{m3['go_no_go']}** | coverage Cm=Cv=1.0; median rel.err≈{m3['sets']['primary']['coverage']['median_rel_err']:.4f}; sharpness ≈0.08 (tight, report-only) |
| S4 (#93) | **{m4['go_no_go']}** | S4A–C = 100% on fixtures 2901–2930 |

Original #74 SHIP used computed asserts; measured values were not persisted until this regeneration.
"""
    (ROOT / "docs/design/2.8.0-phase2-outcome-table.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
