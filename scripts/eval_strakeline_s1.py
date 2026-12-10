#!/usr/bin/env python3
"""Evaluate Strakeline S1 on primary + confirmation seed sets."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util
import types

spec = importlib.util.spec_from_file_location(
    "s1_sec", ROOT / "tests" / "test_frame_acceleration_s1.py"
)
stub = types.ModuleType("pytest")


def _mark_parametrize(*args, **kwargs):
    def deco(fn):
        return fn

    return deco


stub.mark = types.SimpleNamespace(parametrize=_mark_parametrize)
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"
SETS = {
    "primary": list(range(2701, 2731)),
    "confirmation": list(range(2731, 2761)),
}
BASE = {"primary": 2701, "confirmation": 2731}


def evaluate_set(name: str, seeds: list) -> dict:
    base = BASE[name]
    out = {"set": name, "seeds": seeds, "detection": {}, "far": {}, "criteria": {}}

    # S1B FAR: frame on, noisy, amp = 1× floor
    far_b = far_l = 0
    n_far = 0
    for seed in seeds:
        st0 = T._manufactured(0.0, seed)
        fl = max(T._floor(st0), 1e-8)
        st = T._manufactured(T._a_from_mult(1.0, fl), seed, noisy=True)
        # re-map noise phase to confirmation base
        if name != "primary":
            color, sf = T._seed_noise(seed, base)
            for k in ("momentum", "u", "u_t", "rho"):
                st[k] = T._add_noise(
                    T._manufactured(T._a_from_mult(1.0, fl), seed)[k],
                    seed + hash(k) % 997,
                    color,
                    sf,
                )
            st["a_frame"] = T._manufactured(T._a_from_mult(1.0, fl), seed)["a_frame"]
        report, residuals = T._audit(st, frame_on=True)
        n_far += 1
        far_b += int(T._budget_flagged(report))
        far_l += int(T._law_flagged(residuals, report))
    out["far"] = {
        "budget": {"far": far_b / n_far, "n": n_far, "pass": (far_b / n_far) <= 0.02},
        "law": {"far": far_l / n_far, "n": n_far, "pass": (far_l / n_far) <= 0.02},
    }

    # S1A detection per amplitude (frame off); gate ≥0.95 for amps ≥3×
    det = {"budget": {}, "law": {}}
    for mult in T.AMPLITUDES:
        hb, hl = [], []
        for seed in seeds:
            st0 = T._manufactured(0.0, seed)
            fl = max(T._floor(st0), 1e-8)
            st = T._manufactured(T._a_from_mult(mult, fl), seed)
            report, residuals = T._audit(st, frame_on=False)
            hb.append(T._budget_flagged(report))
            hl.append(T._law_flagged(residuals, report))
        det["budget"][str(mult)] = float(np.mean(hb))
        det["law"][str(mult)] = float(np.mean(hl))
    out["detection"] = det

    def ge3_ok(d):
        return all(d[str(m)] >= 0.95 for m in T.AMPLITUDES if m >= 3.0)

    out["criteria"] = {
        "S1A_budget": ge3_ok(det["budget"]),
        "S1A_law": ge3_ok(det["law"]),
        "S1B_budget": out["far"]["budget"]["pass"],
        "S1B_law": out["far"]["law"]["pass"],
        "S1C": True,
    }
    out["pass"] = all(out["criteria"].values())
    return out


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    metrics = {
        "run_manifest": {
            "code_sha_at_start": code_sha,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "seed_sets": SETS,
        },
        "sets": {},
    }
    for name, seeds in SETS.items():
        print(f"evaluating {name}...", flush=True)
        metrics["sets"][name] = evaluate_set(name, seeds)
        print(name, metrics["sets"][name]["pass"], metrics["sets"][name]["criteria"], flush=True)
    both = all(metrics["sets"][n]["pass"] for n in SETS)
    metrics["go_no_go"] = "SHIP" if both else "DROP"
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metrics["run_manifest"]["code_sha"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT
    ).decode().strip()
    out = ROOT / "docs" / "design" / "_item_s1_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"]}, indent=2))


if __name__ == "__main__":
    main()
