#!/usr/bin/env python3
"""S3 metrics + interval sharpness (report-only) on frozen code."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

spec = importlib.util.spec_from_file_location("s3", ROOT / "tests" / "test_oscillator_s3.py")
stub = types.ModuleType("pytest")
stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f))
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

FROZEN_SHA = "01a09b03d00512d1d8897884f2a07f364decef56"
PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"
SETS = {"primary": list(range(2841, 2871)), "confirmation": list(range(2871, 2901))}


def sharpness_by_noise(seeds):
    """Median |half-width| / |true| for C_m and C_v, per σ × colour."""
    out = {}
    for sigma in T.SIGMAS:
        for kind in T.NOISE_KINDS:
            key = f"{kind}_{sigma:g}"
            w_m, w_v, cover_m, cover_v, errs = [], [], [], [], []
            for seed in seeds:
                st = T.multi_freq_fixture(seed, noise=sigma, noise_kind=kind)
                row = T._run(st)["oscillator_reports"][0]
                if not row.get("identifiable"):
                    continue
                Cm, Cv = st["Cm_true"], st["Cv_true"]
                hm, hv = row["error_half_width_Cm"], row["error_half_width_Cv"]
                w_m.append(abs(hm) / max(abs(Cm), 1e-30))
                w_v.append(abs(hv) / max(abs(Cv), 1e-30))
                cover_m.append(abs(row["C_m"] - Cm) <= hm)
                cover_v.append(abs(row["C_v"] - Cv) <= hv)
                errs.append(abs(row["C_m"] - Cm) / max(abs(Cm), 1e-30))
                errs.append(abs(row["C_v"] - Cv) / max(abs(Cv), 1e-30))
            out[key] = {
                "n": len(w_m),
                "coverage_Cm": float(np.mean(cover_m)) if cover_m else None,
                "coverage_Cv": float(np.mean(cover_v)) if cover_v else None,
                "sharpness_Cm_median": float(np.median(w_m)) if w_m else None,
                "sharpness_Cv_median": float(np.median(w_v)) if w_v else None,
                "median_rel_err": float(np.median(errs)) if errs else None,
            }
    return out


def evaluate(name, seeds):
    cov = T.coverage_trials(seeds)
    ni = T.ni_rate(seeds)
    sw = T.sw_interval_pass(seeds)
    sharp = sharpness_by_noise(seeds)
    # Collect point estimates for figures
    points = []
    for seed in seeds[:12]:
        st = T.multi_freq_fixture(seed, noise=1e-4, noise_kind="white")
        row = T._run(st)["oscillator_reports"][0]
        if row.get("identifiable"):
            points.append(
                {
                    "seed": seed,
                    "Cm": row["C_m"],
                    "Cv": row["C_v"],
                    "Cm_true": st["Cm_true"],
                    "Cv_true": st["Cv_true"],
                    "hCm": row["error_half_width_Cm"],
                    "hCv": row["error_half_width_Cv"],
                }
            )
    criteria = {
        "S3A": bool(cov["pass_S3A"]),
        "S3B": bool(cov["pass_S3B"]),
        "S3C": bool(ni["pass_S3C"]),
        "S3D": bool(sw["pass_S3D"]),
    }
    return {
        "set": name,
        "coverage": {k: cov[k] for k in ("n", "coverage_Cm", "coverage_Cv", "band", "median_rel_err")},
        "sharpness_by_noise": sharp,
        "ni": {k: ni[k] for k in ("rate", "n")},
        "stokes_wang": {k: sw[k] for k in ("fails", "n", "pass_S3D")},
        "estimate_samples": points,
        "criteria": criteria,
        "pass": all(criteria.values()),
        "sharpness_note": _sharpness_note(sharp),
    }


def _sharpness_note(sharp: dict) -> str:
    vals = [
        v["sharpness_Cm_median"]
        for v in sharp.values()
        if v.get("sharpness_Cm_median") is not None
    ] + [
        v["sharpness_Cv_median"]
        for v in sharp.values()
        if v.get("sharpness_Cv_median") is not None
    ]
    if not vals:
        return "no identifiable patches"
    med = float(np.median(vals))
    if med > 0.5:
        return f"intervals are wide (median relative half-width ≈ {med:.2f})"
    if med > 0.2:
        return f"intervals are moderately wide (median relative half-width ≈ {med:.2f})"
    return f"intervals are relatively tight (median relative half-width ≈ {med:.3f})"


def main():
    started = datetime.now(timezone.utc).isoformat()
    metrics = {
        "run_manifest": {
            "code_sha": FROZEN_SHA,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "parameter_changes": "none",
            "model": {
                "F_fluid": "-C_m*m_d*yddot - C_v*(rho*D*U)*ydot",
                "C_v_norm": "rho_D_U",
                "SW_KC_max": 0.2,
                "SW_beta_range": [10.0, 1000.0],
            },
        },
        "sets": {},
    }
    for name, seeds in SETS.items():
        print("evaluating", name, flush=True)
        metrics["sets"][name] = evaluate(name, seeds)
        print(name, metrics["sets"][name]["pass"], metrics["sets"][name]["sharpness_note"], flush=True)
    metrics["go_no_go"] = "SHIP" if all(metrics["sets"][n]["pass"] for n in SETS) else "DROP"
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (ROOT / "docs/design/_item_s3_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"]}, indent=2))


if __name__ == "__main__":
    main()
