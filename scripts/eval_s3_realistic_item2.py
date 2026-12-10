#!/usr/bin/env python3
"""
2.9.0 Item 2 — S3 realistic force signals (dual seed sets).

Gate path matches production: OscillatorSpec never receives true f0; bandpass
estimates f0 from y via Welch; transient fixtures use default last-70% window.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import OscillatorSpec, ResidualEngine, audit, stokes_wang_coefficients

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "design"
FIG = DESIGN / "figures_2.9.0"
FIG.mkdir(parents=True, exist_ok=True)

RHO, D = 1.0, 1.0
NT = 1024
DT = 1.0 / 256.0  # longer physical time for transient/AM
F0 = 4.0
CM_TRUE, CV_TRUE = 1.2, 0.8
RAMP_FRACS = (0.10, 0.20, 0.30, 0.40)
SEEDS_P = list(range(4501, 4531))
SEEDS_C = list(range(4531, 4561))


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _phase(seed: int, base: int) -> Tuple[str, float]:
    return (("white", 1e-4), ("white", 1e-3), ("pink", 1e-4), ("pink", 1e-3))[(seed - base) % 4]


def _pink(rng: np.random.Generator, n: int) -> np.ndarray:
    w = rng.normal(0.0, 1.0, size=n)
    f = np.fft.rfftfreq(n)
    f = np.maximum(f, 1.0 / n)
    scale = 1.0 / np.sqrt(f)
    scale[0] = 0.0
    y = np.fft.irfft(np.fft.rfft(w) * scale, n=n)
    return y / (float(np.std(y)) + 1e-30)


def _noise(sig: np.ndarray, seed: int, color: str, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return sig
    rng = np.random.default_rng(seed)
    amp = sigma * float(np.std(sig) + 1e-30)
    if color == "pink":
        return sig + amp * _pink(rng, sig.size)
    return sig + rng.normal(0.0, amp, size=sig.shape)


def _force(y: np.ndarray, Cm: float, Cv: float) -> Tuple[np.ndarray, float]:
    ydot = np.gradient(y, DT)
    yddot = np.gradient(ydot, DT)
    md = RHO * np.pi * D**2 / 4.0
    U = float(np.sqrt(np.mean(ydot**2)) or 1.0)
    F = -Cm * md * yddot - Cv * (RHO * D * U) * ydot
    return F, U


def _run(y, F, U, **kw) -> Dict[str, Any]:
    # Never pass true f0
    spec = OscillatorSpec(y=y, F_fluid=F, rho=RHO, D=D, U=U, dt=DT, m=1.0, k=100.0, **kw)
    eng = ResidualEngine(laws=[], oscillator_specs=[spec])
    state = {"y": y, "F": F, "ht": DT}
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)["oscillator_reports"][0]


def _in(true: float, est: float, half: float) -> bool:
    return bool(np.isfinite(est) and np.isfinite(half) and abs(true - est) <= half)


def fixture_harmonic(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    y = 0.05 * np.sin(2 * np.pi * F0 * t)
    F, U = _force(y, CM_TRUE, CV_TRUE)
    F_fund_rms = float(np.sqrt(np.mean(F**2)))
    rng = np.random.default_rng(seed)
    a2 = 0.20 * F_fund_rms
    a3 = 0.20 * F_fund_rms
    F = F + a2 * np.sin(4 * np.pi * F0 * t + rng.uniform(0, 2 * np.pi))
    F = F + a3 * np.sin(6 * np.pi * F0 * t + rng.uniform(0, 2 * np.pi))
    return {"y": y, "F": F, "U": U, "class": "H", "kw": {"bandpass": True, "window": "full"}}


def fixture_noise(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    y0 = 0.05 * np.sin(2 * np.pi * F0 * t) + 0.03 * np.sin(2 * np.pi * 1.7 * F0 * t)
    F, U = _force(y0, CM_TRUE, CV_TRUE)
    color, sf = _phase(seed, base)
    y = _noise(y0, seed, color, sf)
    return {"y": y, "F": F, "U": U, "class": "N", "kw": {"bandpass": False, "window": "full"}}


def fixture_am(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    m = 0.25
    fm = 0.05 * F0
    A = 0.05 * (1.0 + m * np.sin(2 * np.pi * fm * t))
    y = A * np.sin(2 * np.pi * F0 * t)
    F, U = _force(y, CM_TRUE, CV_TRUE)
    return {"y": y, "F": F, "U": U, "class": "AM", "kw": {"bandpass": True, "window": "sliding", "n_windows": 5}}


def fixture_transient(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    r = RAMP_FRACS[seed % 4]
    ramp = np.clip(t / max(r * t[-1], 1e-12), 0.0, 1.0)
    y = 0.05 * ramp * np.sin(2 * np.pi * F0 * t)
    F, U = _force(y, CM_TRUE, CV_TRUE)
    return {
        "y": y,
        "F": F,
        "U": U,
        "class": "T",
        "ramp": r,
        "kw": {"bandpass": True, "window": "steady"},  # default last 70%; no t_range
    }


def fixture_switching(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    half = NT // 2
    y = np.zeros(NT)
    y[:half] = 0.05 * np.sin(2 * np.pi * F0 * t[:half])
    y[half:] = 0.05 * np.sin(2 * np.pi * 1.3 * F0 * t[half:])
    F, U = _force(y, CM_TRUE, CV_TRUE)
    return {"y": y, "F": F, "U": U, "class": "SW", "kw": {"bandpass": True, "window": "full"}}


def fixture_ni(seed: int, base: int) -> Dict[str, Any]:
    y = np.full(NT, 1e-12 * (seed % 17))
    return {"y": y, "F": np.zeros(NT), "U": 1.0, "class": "NI", "kw": {"bandpass": False, "window": "full", "m": None, "k": None}}


def fixture_swang(seed: int, base: int) -> Dict[str, Any]:
    sw = stokes_wang_coefficients(KC=0.1, beta=100.0)
    t = np.arange(NT) * DT
    y = 0.04 * np.sin(2 * np.pi * F0 * t) + 0.025 * np.sin(2 * np.pi * 1.6 * F0 * t)
    F, U = _force(y, float(sw["C_m"]), float(sw["C_v"]))
    return {
        "y": y,
        "F": F,
        "U": U,
        "class": "SWANG",
        "sw": sw,
        "kw": {"bandpass": False, "window": "full"},
    }


def fixture_parity(seed: int, base: int) -> Dict[str, Any]:
    """2.8.0-style multi-freq defaults (parity row)."""
    t = np.arange(NT) * DT
    y0 = 0.05 * np.sin(2 * np.pi * 3 * t) + 0.03 * np.sin(2 * np.pi * 7 * t)
    # rescale time base to match DT convention in old tests used NT=512 DT=1/NT
    # here use same shape relative frequencies on our DT grid
    F, U = _force(y0, CM_TRUE, CV_TRUE)
    color, sf = _phase(seed, base)
    y = _noise(y0, seed, color, sf)
    return {"y": y, "F": F, "U": U, "class": "PARITY", "kw": {"bandpass": False, "window": "full"}}


GATE_BUILDERS = {
    "H": fixture_harmonic,
    "N": fixture_noise,
    "AM": fixture_am,
    "T": fixture_transient,
    "NI": fixture_ni,
    "SWANG": fixture_swang,
}
REPORT_BUILDERS = {"SW": fixture_switching, "PARITY": fixture_parity}


def _eval_class(builder, seeds: Sequence[int], base: int) -> Dict[str, Any]:
    hits_m, hits_v, errs, sharp, ni_ok = [], [], [], [], []
    by_ramp: Dict[float, List[float]] = {r: [] for r in RAMP_FRACS}
    f0_err = []
    for seed in seeds:
        fx = builder(seed, base)
        kw = dict(fx["kw"])
        if fx["class"] == "NI":
            spec = OscillatorSpec(
                y=fx["y"], F_fluid=fx["F"], rho=RHO, D=D, U=fx["U"], dt=DT, imply_added=True, name="osc"
            )
            eng = ResidualEngine(laws=[], oscillator_specs=[spec])
            residuals = eng.compute_residuals(
                {"y": fx["y"], "F": fx["F"], "ht": DT}, run_mode="eval", weighted_norms=False
            )
            row = audit(eng.log, last_residual_dict=residuals)["oscillator_reports"][0]
            ni_ok.append(row.get("verdict") == "not_identifiable")
            continue

        row = _run(fx["y"], fx["F"], fx["U"], **kw)
        if fx["class"] == "SWANG":
            sw = fx["sw"]
            ok = row.get("identifiable") and _in(sw["C_m"], row["C_m"], row["error_half_width_Cm"]) and _in(
                sw["C_v"], row["C_v"], row["error_half_width_Cv"]
            )
            hits_m.append(ok)
            hits_v.append(ok)
            continue

        if not row.get("identifiable"):
            continue
        Cm_t, Cv_t = CM_TRUE, CV_TRUE
        if "sw" in fx:
            Cm_t, Cv_t = fx["sw"]["C_m"], fx["sw"]["C_v"]
        hits_m.append(_in(Cm_t, row["C_m"], row["error_half_width_Cm"]))
        hits_v.append(_in(Cv_t, row["C_v"], row["error_half_width_Cv"]))
        e = 0.5 * (
            abs(row["C_m"] - Cm_t) / max(abs(Cm_t), 1e-30)
            + abs(row["C_v"] - Cv_t) / max(abs(Cv_t), 1e-30)
        )
        errs.append(e)
        sharp.append(
            0.5
            * (
                row["error_half_width_Cm"] / max(abs(row["C_m"]), 1e-30)
                + row["error_half_width_Cv"] / max(abs(row["C_v"]), 1e-30)
            )
        )
        if fx["class"] == "T":
            by_ramp[float(fx["ramp"])].append(e)
        if row.get("f0_hat") is not None and np.isfinite(row["f0_hat"]):
            f0_err.append(abs(row["f0_hat"] - F0) / F0)

    n = len(hits_m)
    p, z = 0.90, 2.0
    band = p - z * np.sqrt(p * (1 - p) / max(n, 1)) if n else 0.0
    out = {
        "n": n,
        "coverage_Cm": float(np.mean(hits_m)) if n else float("nan"),
        "coverage_Cv": float(np.mean(hits_v)) if n else float("nan"),
        "band": float(band),
        "median_rel_err": float(np.median(errs)) if errs else float("nan"),
        "sharpness": float(np.median(sharp)) if sharp else float("nan"),
        "ni_rate": float(np.mean(ni_ok)) if ni_ok else None,
        "f0_rel_err_med": float(np.median(f0_err)) if f0_err else None,
        "by_ramp": {str(k): float(np.median(v)) if v else None for k, v in by_ramp.items()},
    }
    return out


def run_set(name: str, seeds: Sequence[int], base: int) -> Dict[str, Any]:
    gate = {}
    for cls, builder in GATE_BUILDERS.items():
        gate[cls] = _eval_class(builder, seeds, base)
    report = {}
    for cls, builder in REPORT_BUILDERS.items():
        report[cls] = _eval_class(builder, seeds, base)

    # Criteria
    def cov_pass(block):
        if not np.isfinite(block["coverage_Cm"]):
            return False
        return min(block["coverage_Cm"], block["coverage_Cv"]) >= block["band"] and block["n"] > 0

    def err_pass(block):
        return bool(np.isfinite(block["median_rel_err"]) and block["median_rel_err"] <= 0.10)

    # Pool identifiable gate classes for S3A/S3B (H,N,AM,T) — SWANG separate as S3D; NI as S3C
    pool_hits_m, pool_hits_v, pool_errs = [], [], []
    for cls in ("H", "N", "AM", "T"):
        # re-run pooling from stored? store n only — recompute quick pool
        pass
    # Use per-class then AND
    s3a = all(cov_pass(gate[c]) for c in ("H", "N", "AM", "T"))
    s3b = all(err_pass(gate[c]) for c in ("H", "N", "AM", "T"))
    s3c = (gate["NI"]["ni_rate"] or 0.0) >= 0.95
    # S3D: SWANG — coverage_Cm here means both-in-interval rate
    s3d = (gate["SWANG"]["coverage_Cm"] == 1.0) and (gate["SWANG"]["n"] == len(seeds))

    return {
        "set": name,
        "gate": gate,
        "report": report,
        "criteria": {
            "S3A": bool(s3a),
            "S3B": bool(s3b),
            "S3C": bool(s3c),
            "S3D": bool(s3d),
        },
        "pass": bool(s3a and s3b and s3c and s3d),
    }


def _figures(metrics: Dict[str, Any]) -> None:
    prim = metrics["sets"]["primary"]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    labels, covs, errs = [], [], []
    for cls in ("H", "N", "AM", "T", "SWANG"):
        g = prim["gate"][cls]
        labels.append(cls)
        covs.append(min(g["coverage_Cm"], g["coverage_Cv"]) if np.isfinite(g["coverage_Cm"]) else 0.0)
        errs.append(g["median_rel_err"] if np.isfinite(g.get("median_rel_err", np.nan)) else np.nan)
    x = np.arange(len(labels))
    ax.bar(x - 0.15, covs, width=0.3, label="coverage min", color="#2c5f7c")
    ax.bar(x + 0.15, [0 if not np.isfinite(e) else e for e in errs], width=0.3, label="med rel.err", color="#b85c38")
    ax.axhline(0.845, color="gray", ls="--", lw=1)
    ax.axhline(0.10, color="crimson", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("S3 realistic gate classes (primary)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "item2_s3_gate.png", dpi=160)
    fig.savefig(FIG / "item2_s3_gate.pdf")
    plt.close(fig)

    # Transient by ramp
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    br = prim["gate"]["T"]["by_ramp"]
    xs = [float(k) for k in br]
    ys = [br[k] if br[k] is not None else np.nan for k in br]
    ax.plot(xs, ys, marker="o", color="#2c5f7c")
    ax.axhline(0.10, color="crimson", ls="--")
    ax.set_xlabel("ramp fraction")
    ax.set_ylabel("median rel. err")
    ax.set_title("Transient accuracy vs ramp (report-only)")
    fig.tight_layout()
    fig.savefig(FIG / "item2_s3_transient_ramp.png", dpi=160)
    fig.savefig(FIG / "item2_s3_transient_ramp.pdf")
    plt.close(fig)


def main() -> None:
    t0 = _utcnow()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan_sha = subprocess.check_output(
        ["git", "rev-parse", "origin/docs/2.9.0-plan"], cwd=ROOT, text=True
    ).strip()
    tw0 = time.time()
    sets = {
        "primary": run_set("primary", SEEDS_P, 4501),
        "confirmation": run_set("confirmation", SEEDS_C, 4531),
    }
    decision = "SHIP" if all(sets[n]["pass"] for n in sets) else "DROP"
    metrics = {
        "run_manifest": {
            "code_sha": code_sha,
            "plan_sha": plan_sha,
            "started_utc": t0,
            "finished_utc": _utcnow(),
            "elapsed_s": time.time() - tw0,
            "seeds_primary": [SEEDS_P[0], SEEDS_P[-1]],
            "seeds_confirm": [SEEDS_C[0], SEEDS_C[-1]],
            "gate_path_note": (
                "Production path: bandpass estimates f0 from Welch(y); no true f0; "
                "transient uses default last-70% window; no extra grids."
            ),
        },
        "sets": sets,
        "go_no_go": decision,
    }
    _figures(metrics)
    (DESIGN / "_item2_29_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps({"go_no_go": decision, "primary": sets["primary"]["criteria"], "confirm": sets["confirmation"]["criteria"]}, indent=2))


if __name__ == "__main__":
    main()
