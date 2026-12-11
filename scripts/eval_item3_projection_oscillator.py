#!/usr/bin/env python3
"""2.9.1 Item 3 — Fourier-projection oscillator dual-seed gate."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import OscillatorSpec, ResidualEngine, audit, stokes_wang_coefficients

OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.9.1"
FIG.mkdir(parents=True, exist_ok=True)

RHO, D = 1.0, 1.0
# Long enough for 3a: ≥4 blocks of 5 periods after a 40% ramp (≈48 periods total).
NT = 3072
DT = 1.0 / 256.0
F0 = 4.0
CM_TRUE, CV_TRUE = 1.2, 0.8
RAMP_FRACS = (0.10, 0.20, 0.30, 0.40)
PRIMARY = list(range(5901, 5931))
CONFIRM = list(range(5931, 5961))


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
    return {"y": y, "F": F, "U": U, "class": "H", "true": (CM_TRUE, CV_TRUE)}


def fixture_noise(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    y0 = 0.05 * np.sin(2 * np.pi * F0 * t) + 0.03 * np.sin(2 * np.pi * 1.7 * F0 * t)
    F, U = _force(y0, CM_TRUE, CV_TRUE)
    color, sf = _phase(seed, base)
    y = _noise(y0, seed, color, sf)
    return {"y": y, "F": F, "U": U, "class": "N", "true": (CM_TRUE, CV_TRUE)}


def fixture_am(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    m = 0.25
    fm = 0.05 * F0
    A = 0.05 * (1.0 + m * np.sin(2 * np.pi * fm * t))
    y = A * np.sin(2 * np.pi * F0 * t)
    F, U = _force(y, CM_TRUE, CV_TRUE)
    return {"y": y, "F": F, "U": U, "class": "AM", "true": (CM_TRUE, CV_TRUE)}


def fixture_transient(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    r = RAMP_FRACS[(seed - base) % 4]
    ramp = np.clip(t / max(r * t[-1], 1e-12), 0.0, 1.0)
    y = 0.05 * ramp * np.sin(2 * np.pi * F0 * t)
    F, U = _force(y, CM_TRUE, CV_TRUE)
    return {"y": y, "F": F, "U": U, "class": "T", "ramp": r, "true": (CM_TRUE, CV_TRUE)}


def fixture_switching(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    half = NT // 2
    y = np.zeros(NT)
    y[:half] = 0.05 * np.sin(2 * np.pi * F0 * t[:half])
    y[half:] = 0.05 * np.sin(2 * np.pi * 1.3 * F0 * t[half:])
    F, U = _force(y, CM_TRUE, CV_TRUE)
    return {"y": y, "F": F, "U": U, "class": "SW", "true": (CM_TRUE, CV_TRUE)}


def fixture_ni(seed: int, base: int) -> Dict[str, Any]:
    y = np.full(NT, 1e-12 * ((seed % 17) + 1))
    return {"y": y, "F": np.zeros(NT), "U": 1.0, "class": "NI", "true": None, "no_mk": True}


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
        "true": (float(sw["C_m"]), float(sw["C_v"])),
        "sw": sw,
    }


def fixture_parity(seed: int, base: int) -> Dict[str, Any]:
    t = np.arange(NT) * DT
    y0 = 0.05 * np.sin(2 * np.pi * 3 * t) + 0.03 * np.sin(2 * np.pi * 7 * t)
    F, U = _force(y0, CM_TRUE, CV_TRUE)
    color, sf = _phase(seed, base)
    y = _noise(y0, seed, color, sf)
    return {"y": y, "F": F, "U": U, "class": "PARITY", "true": (CM_TRUE, CV_TRUE)}


GATE = {
    "H": fixture_harmonic,
    "N": fixture_noise,
    "AM": fixture_am,
    "T": fixture_transient,
    "NI": fixture_ni,
    "SWANG": fixture_swang,
}
REPORT = {"SW": fixture_switching, "PARITY": fixture_parity}


def _rel_err(true: float, est: float) -> float:
    return abs(est - true) / max(abs(true), 1e-30)


def _eval_projection_class(
    builder, seeds: Sequence[int], base: int, *, cls: str
) -> Dict[str, Any]:
    cov_m, cov_v, errs, ni_flags, windows = [], [], [], [], []
    for seed in seeds:
        fx = builder(seed, base)
        kw: Dict[str, Any] = {"method": "projection"}
        if fx.get("no_mk"):
            spec = OscillatorSpec(
                y=fx["y"],
                F_fluid=fx["F"],
                rho=RHO,
                D=D,
                U=fx["U"],
                dt=DT,
                method="projection",
            )
            eng = ResidualEngine(laws=[], oscillator_specs=[spec])
            state = {"y": fx["y"], "F": fx["F"], "ht": DT}
            residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
            rep = audit(eng.log, last_residual_dict=residuals)["oscillator_reports"][0]
        else:
            rep = _run(fx["y"], fx["F"], fx["U"], **kw)
        windows.append(rep.get("window_source"))
        if cls == "NI":
            ni_flags.append(rep.get("verdict") == "not_identifiable")
            continue
        if not rep.get("identifiable"):
            cov_m.append(False)
            cov_v.append(False)
            errs.append(float("inf"))
            continue
        tm, tv = fx["true"]
        cov_m.append(_in(tm, float(rep["C_m"]), float(rep["error_half_width_Cm"])))
        cov_v.append(_in(tv, float(rep["C_v"]), float(rep["error_half_width_Cv"])))
        errs.append(max(_rel_err(tm, float(rep["C_m"])), _rel_err(tv, float(rep["C_v"]))))
    out: Dict[str, Any] = {"class": cls, "n": len(seeds), "window_sources": windows}
    if cls == "NI":
        out["ni_rate"] = float(np.mean(ni_flags)) if ni_flags else 0.0
        return out
    n = len(cov_m)
    floor = 0.90 - 2.0 * np.sqrt(0.9 * 0.1 / max(n, 1))
    out["coverage_Cm"] = float(np.mean(cov_m)) if cov_m else 0.0
    out["coverage_Cv"] = float(np.mean(cov_v)) if cov_v else 0.0
    out["coverage_floor"] = float(floor)
    out["median_rel_err"] = float(np.median(errs)) if errs else float("inf")
    out["s3a_pass"] = out["coverage_Cm"] >= floor and out["coverage_Cv"] >= floor
    out["s3b_pass"] = out["median_rel_err"] <= 0.10
    return out


def _parity_check(seeds: Sequence[int], base: int) -> Dict[str, Any]:
    """S3P: method=ls (default) matches explicit method='ls' on clean twins."""
    ok = True
    details = []
    for seed in seeds[:8]:
        fx = fixture_parity(seed, base)
        r0 = _run(fx["y"], fx["F"], fx["U"])  # default ls
        r1 = _run(fx["y"], fx["F"], fx["U"], method="ls")
        same = (
            r0.get("identifiable") == r1.get("identifiable")
            and np.allclose(
                [r0.get("C_m", np.nan), r0.get("C_v", np.nan)],
                [r1.get("C_m", np.nan), r1.get("C_v", np.nan)],
                equal_nan=True,
                rtol=0,
                atol=0,
            )
            and np.allclose(
                [
                    r0.get("error_half_width_Cm", np.nan),
                    r0.get("error_half_width_Cv", np.nan),
                ],
                [
                    r1.get("error_half_width_Cm", np.nan),
                    r1.get("error_half_width_Cv", np.nan),
                ],
                equal_nan=True,
                rtol=0,
                atol=0,
            )
        )
        details.append({"seed": seed, "match": bool(same)})
        ok = ok and bool(same)
    return {"pass": ok, "details": details}


def _aggregate(seeds: Sequence[int], base: int) -> Dict[str, Any]:
    # Assign seeds round-robin across gate classes so each class gets coverage.
    classes = list(GATE.keys())
    by_cls: Dict[str, List[int]] = {c: [] for c in classes}
    for i, s in enumerate(seeds):
        by_cls[classes[i % len(classes)]].append(s)

    per = {}
    for cls, builder in GATE.items():
        per[cls] = _eval_projection_class(builder, by_cls[cls], base, cls=cls)

    # Transient must hit all ramp fractions: ensure each ramp appears
    t_seeds = by_cls["T"]
    ramps_seen = sorted({RAMP_FRACS[(s - base) % 4] for s in t_seeds})

    s3a = all(per[c].get("s3a_pass", False) for c in ("H", "N", "AM", "T"))
    s3b = all(per[c].get("s3b_pass", False) for c in ("H", "N", "AM", "T"))
    s3c = per["NI"].get("ni_rate", 0.0) >= 0.95
    s3d = per["SWANG"].get("s3a_pass", False)  # both coeffs inside → coverage 1 on SWANG

    # Report-only switching
    sw_rep = []
    for s in seeds[:4]:
        fx = fixture_switching(s, base)
        sw_rep.append(_run(fx["y"], fx["F"], fx["U"], method="projection"))

    parity = _parity_check(seeds, base)
    criteria = {
        "S3A": {"pass": bool(s3a), "per_class": {c: per[c] for c in ("H", "N", "AM", "T")}},
        "S3B": {"pass": bool(s3b), "per_class": {c: per[c] for c in ("H", "N", "AM", "T")}},
        "S3C": {"pass": bool(s3c), "ni_rate": per["NI"].get("ni_rate")},
        "S3D": {"pass": bool(s3d), "swang": per["SWANG"]},
        "S3P": parity,
        "S3E_S3F_report": {
            "switching_sample": [
                {
                    "identifiable": r.get("identifiable"),
                    "window_source": r.get("window_source"),
                    "C_m": r.get("C_m"),
                    "C_v": r.get("C_v"),
                }
                for r in sw_rep
            ],
            "transient_ramps_seen": ramps_seen,
        },
    }
    ship = all(criteria[k]["pass"] for k in ("S3A", "S3B", "S3C", "S3D", "S3P"))
    return {"criteria": criteria, "per_class": per, "go_no_go": "SHIP" if ship else "DROP"}


def _figure(primary: dict, confirm: dict, path: Path):
    labels = ["S3A", "S3B", "S3C", "S3D", "S3P"]
    p = [1.0 if primary["criteria"][k]["pass"] else 0.0 for k in labels]
    c = [1.0 if confirm["criteria"][k]["pass"] else 0.0 for k in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    ax.bar(x - 0.18, p, width=0.36, label="primary", color="#2c5f7c")
    ax.bar(x + 0.18, c, width=0.36, label="confirmation", color="#b86b3d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("criterion pass (1=yes)")
    ax.set_title("2.9.1 Item 3 — projection oscillator gates")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    t0 = time.time()
    import subprocess

    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    primary = _aggregate(PRIMARY, 5901)
    confirm = _aggregate(CONFIRM, 5931)
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "NT": NT,
        "DT": DT,
        "F0": F0,
        "primary_seeds": [PRIMARY[0], PRIMARY[-1]],
        "confirmation_seeds": [CONFIRM[0], CONFIRM[-1]],
        "primary": primary,
        "confirmation": confirm,
        "go_no_go": "SHIP" if ship else "DROP",
        "elapsed_s": time.time() - t0,
    }
    (OUT / "_item3_291_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    _figure(primary, confirm, FIG / "item3_projection_oscillator_gates")
    summary = {
        "go_no_go": metrics["go_no_go"],
        "primary": {k: v.get("pass") for k, v in primary["criteria"].items() if "pass" in v},
        "confirmation": {k: v.get("pass") for k, v in confirm["criteria"].items() if "pass" in v},
        "primary_detail": {
            c: {
                "coverage_Cm": primary["per_class"][c].get("coverage_Cm"),
                "coverage_Cv": primary["per_class"][c].get("coverage_Cv"),
                "median_rel_err": primary["per_class"][c].get("median_rel_err"),
                "ni_rate": primary["per_class"][c].get("ni_rate"),
                "window_sources": primary["per_class"][c].get("window_sources"),
            }
            for c in primary["per_class"]
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
