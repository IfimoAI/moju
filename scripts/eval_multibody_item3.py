#!/usr/bin/env python3
"""
2.9.0 Item 3 dual-set evaluation — multi-body piggyback masks.

Gate path matches production: explicit per-body wall masks via piggyback_pair /
BoundarySpec; shared FrameAccelerationSpec; rectangular CV enclosing the pair.
No interior-field shortcuts beyond what BC masks already use (wall band only).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import (
    BoundarySpec,
    ConservationSpec,
    FrameAccelerationSpec,
    ResidualEngine,
    audit,
    bands_disjoint,
    min_resolvable_gap,
    piggyback_pair,
)
from moju.monitor.auditor import ADM_HIGH_THRESHOLD
from moju.monitor.conservation import KAPPA, estimate_error_floor

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "design"
FIG = DESIGN / "figures_2.9.0"
FIG.mkdir(parents=True, exist_ok=True)

D = 1.0
D_OVER = 0.25
GAPS = (0.1, 0.25)
N_EVAL = 64
N_GRID = (32, 48, 64, 96)
EPS_REF = 1e-2
AMPS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
BODIES = ("main", "piggy")
DELTA_OVER_H = 1.5

SEEDS_PRIMARY = list(range(4701, 4851))
SEEDS_CONFIRM = list(range(4851, 5001))
PLAN_SHA = "1722a9afffffffffffffffffffffffffffffffff"  # filled at runtime


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _phase(seed: int, base: int) -> Tuple[str, float]:
    p = (int(seed) - int(base)) % 4
    return (("white", 1e-4), ("white", 1e-3), ("pink", 1e-4), ("pink", 1e-3))[p]


def _clopper_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    phat = (k + 1.0) / (n + 2.0)
    z = 1.6448536269514722
    se = (phat * (1.0 - phat) / n) ** 0.5
    return float(min(1.0, phat + z * se))


def _is_flagged(row: Dict[str, Any]) -> bool:
    level = row.get("admissibility_level")
    if level is not None and level != "High Admissibility":
        return True
    score = row.get("admissibility_score")
    if score is None:
        return False
    try:
        return float(score) < float(ADM_HIGH_THRESHOLD)
    except (TypeError, ValueError):
        return True


def _domain(n: int, g_over_d: float) -> Tuple[np.ndarray, np.ndarray, float]:
    width = 1.75 + float(g_over_d) * D + 0.1
    half = 0.5 * width
    x = np.linspace(-half, half, int(n))
    y = np.linspace(-half, half, int(n))
    h = float(x[1] - x[0])
    return x, y, h


def _add_noise(arr: np.ndarray, seed: int, color: str, sigma_frac: float) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    a = np.asarray(arr, dtype=float)
    rms = float(np.sqrt(np.mean(a**2))) or 1.0
    white = rng.normal(0.0, sigma_frac * rms, size=a.shape)
    if color == "white":
        return a + white
    pink = np.cumsum(white, axis=-1)
    return a + pink * ((float(np.std(white)) or 1.0) / (float(np.std(pink)) or 1.0))


def _geo(n: int, g_over_d: float):
    x, y, h = _domain(n, g_over_d)
    geo = piggyback_pair(D=D, d_over_D=D_OVER, G_over_D=g_over_d, x=x, y=y, band=DELTA_OVER_H * h)
    geo["x"] = x
    geo["y"] = y
    geo["h"] = h
    geo["disjoint"] = bands_disjoint(geo)
    geo["G_min"] = min_resolvable_gap(h, delta_over_h=DELTA_OVER_H)
    return geo


def _clean_field(geo, *, nt: int = 8) -> np.ndarray:
    return np.zeros((nt, geo["y"].size, geo["x"].size), dtype=float)


def _audit_bodies(u: np.ndarray, geo) -> Dict[str, Any]:
    h = float(geo["h"])
    state = {"x": geo["x"], "y": geo["y"], "hx": h, "hy": h, "u": u}
    specs = [
        BoundarySpec("noslip", {"name": "main", "mask": geo["main"]}, 0.0, state_key="u"),
        BoundarySpec("noslip", {"name": "piggy", "mask": geo["piggy"]}, 0.0, state_key="u"),
    ]
    eng = ResidualEngine(laws=[], constants={"hx": h, "hy": h, "bc_eps_ref": EPS_REF}, boundary_specs=specs)
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)


def _body_flagged(report: Dict[str, Any], body: str) -> bool:
    key = f"boundary_conditions/{body}/noslip"
    row = (report.get("per_key") or {}).get(key)
    return bool(row and _is_flagged(row))


def _body_rnorm(report: Dict[str, Any], body: str) -> float:
    key = f"boundary_conditions/{body}/noslip"
    row = (report.get("per_key") or {}).get(key) or {}
    for cand in ("r_norm", "R_norm", "admissibility_score"):
        if cand in row and row[cand] is not None:
            try:
                # score is decreasing in severity; prefer explicit r_norm from locations
                pass
            except Exception:
                pass
    for loc in report.get("violation_locations") or []:
        if loc.get("segment") == body:
            return float(loc.get("r_norm") or 0.0)
    # fallback: invert score if present
    score = row.get("admissibility_score")
    if score is not None:
        try:
            return max(0.0, 1.0 - float(score))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _inject(u: np.ndarray, geo, body: str, amp: float) -> np.ndarray:
    out = np.array(u, copy=True, dtype=float)
    out[:, geo[body]] = float(amp)
    return out


def _far_unit(seed: int, base: int, g_over_d: float, twin: str, body: str) -> bool:
    geo = _geo(N_EVAL, g_over_d)
    u = _clean_field(geo)
    if twin == "noisy":
        color, sf = _phase(seed, base)
        # noise on full field including wall band (production-like)
        u = _add_noise(u, seed, color, sf)
        # restore exact zero? No — noisy twin leaves noise on walls (BC 2.8.0 rule)
    report = _audit_bodies(u, geo)
    return _body_flagged(report, body)


def _detection_trial(
    seed: int,
    g_over_d: float,
    body: str,
    amp_mult: float,
    sign: float,
) -> Tuple[bool, bool]:
    """Return (flagged_guilty, localisation_ok)."""
    geo = _geo(N_EVAL, g_over_d)
    amp = float(sign) * float(amp_mult) * EPS_REF
    u = _inject(_clean_field(geo), geo, body, amp)
    report = _audit_bodies(u, geo)
    flagged = _body_flagged(report, body)
    other = "piggy" if body == "main" else "main"
    # Localisation: among detections, max r_norm body == injected, and segment present
    r_g = _body_rnorm(report, body)
    r_o = _body_rnorm(report, other)
    locs = report.get("violation_locations") or []
    seg_ok = any(loc.get("segment") == body for loc in locs)
    loc_ok = bool(flagged and seg_ok and r_g >= r_o - 1e-12)
    return flagged, loc_ok


def _mb_s1(seed: int, *, frame_on: bool, amp_mult: float) -> bool:
    """Shared frame on pair CV; return budget flagged."""
    g = 0.25
    geo = _geo(N_EVAL, g)
    nt = 24
    t = np.linspace(0.0, 1.0, nt)
    ht = float(t[1] - t[0])
    x, y, h = geo["x"], geo["y"], float(geo["h"])
    # baseline admissible amp scale
    rho0 = np.ones((nt, y.size, x.size))
    mom0 = np.zeros_like(rho0)
    info = estimate_error_floor(
        mom0,
        np.zeros_like(mom0),
        np.zeros_like(mom0),
        None,
        hx=h,
        hy=h,
        ht=ht,
        mask=np.ones_like(mom0, dtype=bool),
    )
    e_floor = max(float(info["E_floor"]), EPS_REF)
    phase = np.sin(2.0 * np.pi * t)
    peak = float(np.max(np.abs(phase))) or 1.0
    a_t = float(amp_mult) * e_floor * phase / peak
    a = np.broadcast_to(a_t[:, None, None], mom0.shape).copy()
    u = np.zeros_like(a)
    for it in range(nt):
        trap = getattr(np, "trapezoid", None) or np.trapz
        u[it] = -trap(a_t[: it + 1], t[: it + 1]) if it else 0.0
    u_t = -a
    # CV box
    ys, xs = np.where(geo["union_disk"])
    pad = max(2, int(0.05 / h))
    by0, by1 = max(0, int(ys.min()) - pad), min(y.size, int(ys.max()) + pad + 1)
    bx0, bx1 = max(0, int(xs.min()) - pad), min(x.size, int(xs.max()) + pad + 1)
    state = {
        "x": x,
        "y": y,
        "t": t,
        "hx": h,
        "hy": h,
        "ht": ht,
        "rho": rho0,
        "u": u,
        "u_t": u_t,
        "momentum": rho0 * u,
        "momentum_flux": np.zeros_like(u),
        "momentum_flux_y": np.zeros_like(u),
        "a_frame": a,
    }
    vol = {"name": "pair_cv", "bounds_x": (bx0, bx1), "bounds_y": (by0, by1)}
    spec = FrameAccelerationSpec(
        a_frame=a,
        apply_to_conservation=bool(frame_on),
        apply_to_laws=bool(frame_on),
    )
    eng = ResidualEngine(
        laws=[],
        constants={"hx": h, "hy": h, "ht": ht},
        conservation_specs=[ConservationSpec("momentum", vol)],
        frame_acceleration=spec,
    )
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    budgets = report.get("conservation_budgets") or []
    return bool(budgets and budgets[0].get("flagged"))


def _geom_error_vs_n() -> List[Dict[str, Any]]:
    rows = []
    for g in GAPS:
        for n in N_GRID:
            geo = _geo(n, g)
            # geometric interp proxy: fraction of band cells vs continuous annulus area / cell area
            h = float(geo["h"])
            for body, R in geo["radii"].items():
                band = geo[body]
                n_cells = int(band.sum())
                # continuous annulus area ≈ 2 π R δ
                a_cont = 2.0 * np.pi * float(R) * DELTA_OVER_H * h
                a_cells = n_cells * h * h
                rel = abs(a_cells - a_cont) / max(a_cont, 1e-30)
                rows.append(
                    {
                        "G_over_D": g,
                        "N": n,
                        "h": h,
                        "body": body,
                        "n_cells": n_cells,
                        "rel_area_err": float(rel),
                        "disjoint": bool(geo["disjoint"]),
                        "G": float(geo["G"]),
                        "G_min": float(geo["G_min"]),
                        "resolves": bool(geo["G"] > geo["G_min"]),
                    }
                )
    return rows


def run_set(name: str, seeds: Sequence[int], base: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"set": name, "n_seeds": len(seeds), "base": base}

    # MB-G characterisation
    out["mb_g"] = _geom_error_vs_n()

    # FAR per (gap, twin, body)
    far_rows = []
    for g in GAPS:
        geo = _geo(N_EVAL, g)
        if not geo["disjoint"]:
            far_rows.append(
                {
                    "G_over_D": g,
                    "skipped": True,
                    "reason": "overlapping_bands",
                    "G_min": geo["G_min"],
                    "G": geo["G"],
                }
            )
            continue
        for twin in ("analytic", "noisy"):
            for body in BODIES:
                flags = [_far_unit(s, base, g, twin, body) for s in seeds]
                k = int(np.sum(flags))
                n = len(flags)
                far_rows.append(
                    {
                        "G_over_D": g,
                        "twin": twin,
                        "body": body,
                        "flagged": k,
                        "n": n,
                        "far": k / n,
                        "ucb95": _clopper_upper(k, n),
                        "pass": (k / n) <= 0.02 and n >= 150,
                    }
                )
    out["mb_c"] = far_rows

    # Detection / localisation (clean analytic; strict per-sign) on gaps that resolve
    det = {g: {b: {"ge3": [], "x1": [], "loc": []} for b in BODIES} for g in GAPS}
    for g in GAPS:
        if not _geo(N_EVAL, g)["disjoint"]:
            continue
        for seed in seeds[::5]:  # 30 seeds × signs × amps keeps runtime sane; still >> for rate
            for body in BODIES:
                for amp_mult in AMPS:
                    for sgn in (-1.0, 1.0):
                        flagged, loc_ok = _detection_trial(seed, g, body, amp_mult, sgn)
                        if amp_mult >= 3.0:
                            det[g][body]["ge3"].append(flagged)
                            det[g][body]["loc"].append(loc_ok)
                        if abs(amp_mult - 1.0) < 1e-12:
                            det[g][body]["x1"].append(flagged)
    mb_ab = []
    for g in GAPS:
        for body in BODIES:
            ge3 = det[g][body]["ge3"]
            x1 = det[g][body]["x1"]
            loc = det[g][body]["loc"]
            if not ge3:
                mb_ab.append({"G_over_D": g, "body": body, "skipped": True})
                continue
            row = {
                "G_over_D": g,
                "body": body,
                "det_ge3": float(np.mean(ge3)),
                "n_ge3": len(ge3),
                "det_1x": float(np.mean(x1)) if x1 else 0.0,
                "n_1x": len(x1),
                "loc": float(np.mean(loc)) if loc else 0.0,
                "pass_a": float(np.mean(ge3)) >= 0.95,
                "pass_b": float(np.mean(x1)) >= 0.80 if x1 else False,
                "pass_l": float(np.mean(loc)) >= 0.95 if loc else False,
            }
            mb_ab.append(row)
    out["mb_ab_l"] = mb_ab

    # MB-S1: detection frame off @ ≥3×; FAR frame on
    s1_det = []
    s1_far = []
    for seed in seeds[::5]:
        for mult in (3.0, 5.0, 10.0):
            s1_det.append(_mb_s1(seed, frame_on=False, amp_mult=mult))
        s1_far.append(_mb_s1(seed, frame_on=True, amp_mult=1.0))
    out["mb_s1"] = {
        "det_ge3": float(np.mean(s1_det)) if s1_det else 0.0,
        "n_det": len(s1_det),
        "far": float(np.mean(s1_far)) if s1_far else 0.0,
        "n_far": len(s1_far),
        "far_ucb95": _clopper_upper(int(np.sum(s1_far)), len(s1_far)) if s1_far else 1.0,
        "pass_a": float(np.mean(s1_det)) >= 0.95 if s1_det else False,
        "pass_b": (float(np.mean(s1_far)) <= 0.02) if s1_far else False,
    }
    return out


def _figures(metrics: Dict[str, Any]) -> None:
    # Gap resolution vs N
    rows = metrics["primary"]["mb_g"]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for g in GAPS:
        xs, ys = [], []
        for n in N_GRID:
            sub = [r for r in rows if r["G_over_D"] == g and r["N"] == n and r["body"] == "main"]
            if sub:
                xs.append(n)
                ys.append(1.0 if sub[0]["resolves"] else 0.0)
        ax.plot(xs, ys, marker="o", label=f"G/D={g}")
    ax.set_xlabel("N")
    ax.set_ylabel("gap resolved (G > 2δ)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Piggyback gap resolution vs grid")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "item3_gap_resolution.png", dpi=160)
    fig.savefig(FIG / "item3_gap_resolution.pdf")
    plt.close(fig)

    # FAR bars
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    labels, vals = [], []
    for row in metrics["primary"]["mb_c"]:
        if row.get("skipped"):
            continue
        labels.append(f"G{row['G_over_D']}/{row['body'][0]}/{row['twin'][0]}")
        vals.append(row["far"])
    ax.bar(range(len(vals)), vals, color="#2c5f7c")
    ax.axhline(0.02, color="crimson", ls="--", lw=1, label="FAR=0.02")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("FAR")
    ax.set_title("Item 3 FAR (primary)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "item3_far.png", dpi=160)
    fig.savefig(FIG / "item3_far.pdf")
    plt.close(fig)

    # Detection
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for row in metrics["primary"]["mb_ab_l"]:
        if row.get("skipped"):
            continue
        ax.scatter([row["det_1x"]], [row["det_ge3"]], s=60, label=f"G{row['G_over_D']} {row['body']}")
    ax.axhline(0.95, color="gray", ls="--", lw=1)
    ax.axvline(0.80, color="gray", ls=":", lw=1)
    ax.set_xlabel("det @ 1×ε_ref")
    ax.set_ylabel("det @ ≥3×ε_ref")
    ax.set_title("Item 3 detection (primary)")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "item3_detection.png", dpi=160)
    fig.savefig(FIG / "item3_detection.pdf")
    plt.close(fig)


def _pass_set(block: Dict[str, Any]) -> Tuple[bool, List[str]]:
    fails = []
    claimed_gaps = []
    for row in block["mb_c"]:
        if row.get("skipped"):
            continue
        claimed_gaps.append(row["G_over_D"])
        if not row.get("pass"):
            fails.append(f"MB-C {row}")
    for row in block["mb_ab_l"]:
        if row.get("skipped"):
            continue
        if not row.get("pass_a"):
            fails.append(f"MB-A {row}")
        if not row.get("pass_b"):
            fails.append(f"MB-B {row}")
        if not row.get("pass_l"):
            fails.append(f"MB-L {row}")
    s1 = block["mb_s1"]
    if not s1.get("pass_a"):
        fails.append(f"MB-S1A {s1}")
    if not s1.get("pass_b"):
        fails.append(f"MB-S1B {s1}")
    # Honesty: 0.1 claim only if present in non-skipped FAR rows
    return (len(fails) == 0), fails


def main() -> None:
    import subprocess

    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan_sha = subprocess.check_output(
        ["git", "rev-parse", "origin/docs/2.9.0-plan"], cwd=ROOT, text=True
    ).strip()
    t0 = _utcnow()
    t_wall0 = time.time()
    primary = run_set("primary", SEEDS_PRIMARY, 4701)
    confirm = run_set("confirmation", SEEDS_CONFIRM, 4851)
    t1 = _utcnow()
    metrics = {
        "code_sha": code_sha,
        "plan_sha": plan_sha,
        "started": t0,
        "finished": t1,
        "elapsed_s": time.time() - t_wall0,
        "N_eval": N_EVAL,
        "seeds_primary": [SEEDS_PRIMARY[0], SEEDS_PRIMARY[-1]],
        "seeds_confirm": [SEEDS_CONFIRM[0], SEEDS_CONFIRM[-1]],
        "primary": primary,
        "confirmation": confirm,
        "gate_path_note": (
            "Production path: per-body BoundarySpec masks from piggyback_pair "
            "(δ=1.5h wall band), shared FrameAccelerationSpec, rectangular pair CV. "
            "No true frequencies, no multi-grid, no interior-filled shortcut fields."
        ),
    }
    ok_p, fail_p = _pass_set(primary)
    ok_c, fail_c = _pass_set(confirm)
    # Which gaps claimed
    gaps_ok = sorted(
        {
            r["G_over_D"]
            for r in primary["mb_c"]
            if not r.get("skipped") and r.get("pass")
        }
    )
    decision = "SHIP" if (ok_p and ok_c) else "DROP"
    if decision == "SHIP" and 0.1 not in gaps_ok:
        decision = "SHIP (G/D=0.25 only; G/D=0.1 claim dropped — bands not resolved at N_eval)"
    metrics["decision"] = decision
    metrics["fail_primary"] = fail_p
    metrics["fail_confirm"] = fail_c
    metrics["gaps_shipped"] = gaps_ok

    _figures(metrics)
    (DESIGN / "_item3_29_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps({"decision": decision, "gaps": gaps_ok, "ok_p": ok_p, "ok_c": ok_c}, indent=2))


if __name__ == "__main__":
    main()
