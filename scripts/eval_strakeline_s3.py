#!/usr/bin/env python3
"""Evaluate Strakeline S3 on primary + confirmation seeds."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

spec = importlib.util.spec_from_file_location("s3", ROOT / "tests" / "test_oscillator_s3.py")
stub = types.ModuleType("pytest")
stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f))
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"
SETS = {"primary": list(range(2841, 2871)), "confirmation": list(range(2871, 2901))}


def evaluate(name, seeds):
    cov = T.coverage_trials(seeds)
    ni = T.ni_rate(seeds)
    sw = T.sw_interval_pass(seeds)
    criteria = {
        "S3A": bool(cov["pass_S3A"]),
        "S3B": bool(cov["pass_S3B"]),
        "S3C": bool(ni["pass_S3C"]),
        "S3D": bool(sw["pass_S3D"]),
    }
    return {
        "set": name,
        "seeds": [seeds[0], seeds[-1]],
        "coverage": {k: cov[k] for k in ("n", "coverage_Cm", "coverage_Cv", "band", "median_rel_err")},
        "ni": {k: ni[k] for k in ("rate", "n")},
        "stokes_wang": {k: sw[k] for k in ("fails", "n", "pass_S3D")},
        "criteria": criteria,
        "pass": all(criteria.values()),
    }


def main():
    started = datetime.now(timezone.utc).isoformat()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    metrics = {
        "run_manifest": {
            "code_sha_at_start": code_sha,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "seed_sets": SETS,
            "model": {
                "F_fluid": "-C_m*m_d*yddot - C_v*(rho*D*U)*ydot",
                "m_d": "rho*pi*D^2/4",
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
        print(name, metrics["sets"][name]["pass"], metrics["sets"][name]["criteria"], flush=True)
        print(" coverage", metrics["sets"][name]["coverage"], flush=True)
    metrics["go_no_go"] = "SHIP" if all(metrics["sets"][n]["pass"] for n in SETS) else "DROP"
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metrics["run_manifest"]["code_sha"] = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    )
    out = ROOT / "docs/design/_item_s3_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"]}, indent=2))


if __name__ == "__main__":
    main()
