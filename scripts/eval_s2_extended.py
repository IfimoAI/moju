#!/usr/bin/env python3
"""S2 extended FAR (≥150) + S2C mismatch + E_interp vs grid (frozen code)."""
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

spec = importlib.util.spec_from_file_location("s2", ROOT / "tests" / "test_force_field_s2.py")
stub = types.ModuleType("pytest")
stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f))
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from moju.monitor.force_field import EPS_F, ForceFieldSpec, evaluate_force_field  # noqa: E402

FROZEN_SHA = "ea4001b9b389d121f85234118b67aee0b03b988f"
PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"

SETS = {
    "primary": {
        "original": list(range(2771, 2801)),
        "extension": list(range(2831, 2841)) + list(range(3281, 3391)),
    },
    "confirmation": {
        "original": list(range(2801, 2831)),
        "extension": list(range(3391, 3511)),
    },
}


def clopper_pearson_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k <= 0:
        return float(1.0 - alpha ** (1.0 / n))
    if k >= n:
        return 1.0
    try:
        from scipy.stats import beta

        return float(beta.ppf(1.0 - alpha, k + 1, n - k))
    except Exception:
        return min(1.0, float(k) / n + np.sqrt(0.5 * np.log(2.0 / alpha) / n))


def _far(seeds, builder) -> dict:
    flagged = 0
    for seed in seeds:
        rows = T._audit(builder(seed, mismatch=0.0)).get("force_field_reports") or []
        flagged += int(bool(rows and rows[0]["flagged"]))
    n = len(seeds)
    far = flagged / n
    return {"far": far, "k": flagged, "n": n, "ucb95": clopper_pearson_ucb(flagged, n), "pass": far <= 0.02}


def _detection(seeds) -> dict:
    det = {}
    for mult in T.AMPS:
        hits = []
        for seed in seeds:
            st0 = T._stokes_fixture(seed, mismatch=0.0)
            F = float(np.linalg.norm(st0["force_ref"][0]))
            Fs = float(st0["force_scale"])
            mis = mult * EPS_F * Fs / max(F, 1e-30)
            rows = T._audit(T._stokes_fixture(seed, mismatch=mis)).get("force_field_reports") or []
            hits.append(bool(rows and rows[0]["flagged"]))
        det[str(mult)] = float(np.mean(hits))
    return det


def _s2c(seeds) -> dict:
    """Relative mismatch on clean refs (mismatch=0) vs Stokes and accel potential."""
    out = {"stokes": [], "accel": []}
    for seed in seeds:
        for kind, builder in (("stokes", T._stokes_fixture), ("accel", T._accel_potential_fixture)):
            st = builder(seed, mismatch=0.0)
            rows = T._audit(st).get("force_field_reports") or []
            row = rows[0] if rows else {}
            out[kind].append(
                {
                    "seed": seed,
                    "relative_mismatch": float(row.get("relative_mismatch", np.nan)),
                    "error_floor": float(row.get("error_floor", np.nan)),
                    "E_interp": float(row.get("E_interp", np.nan)),
                    "flagged": bool(row.get("flagged", True)),
                    "F_scale": float(st["force_scale"]),
                    "F_ref_norm": float(np.linalg.norm(st["force_ref"][0])),
                }
            )
    summary = {}
    for kind, rows in out.items():
        mm = [r["relative_mismatch"] for r in rows]
        summary[kind] = {
            "n": len(rows),
            "rel_mismatch_max": float(np.nanmax(mm)),
            "rel_mismatch_median": float(np.nanmedian(mm)),
            "all_unflagged": all(not r["flagged"] for r in rows),
            "sample": rows[:3],
        }
    return summary


def _e_interp_vs_grid() -> dict:
    """Characterise E_interp vs resolution on clean Stokes/accel (C_interp=1 frozen)."""
    global_nx = T.NX
    resolutions = [24, 32, 48, 64, 96]
    curves = {"stokes": [], "accel": []}
    for n in resolutions:
        T.NX = T.NY = n
        for kind, builder in (("stokes", T._stokes_fixture), ("accel", T._accel_potential_fixture)):
            st = builder(2771, mismatch=0.0)
            spec = ForceFieldSpec(
                mask=st["mask"],
                force_ref=st["force_ref"],
                force_scale=st["force_scale"],
                nu=st.get("nu"),
                name=kind,
            )
            row = evaluate_force_field(st, [spec])[0]
            curves[kind].append(
                {
                    "N": n,
                    "hx": float(st["hx"]),
                    "E_interp": float(row["E_interp"]),
                    "C_interp": 1.0,
                }
            )
    T.NX = T.NY = global_nx
    return curves


def evaluate(name: str) -> dict:
    cfg = SETS[name]
    seeds = cfg["original"] + cfg["extension"]
    assert len(seeds) >= 150
    print(f"S2 {name}: n={len(seeds)}", flush=True)
    far = {
        "stokes": _far(seeds, T._stokes_fixture),
        "accel": _far(seeds, T._accel_potential_fixture),
    }
    det = _detection(cfg["original"])
    s2c = _s2c(cfg["original"])
    criteria = {
        "S2A": all(det[str(m)] >= 0.95 for m in T.AMPS if m >= 3.0),
        "S2B": all(v["pass"] for v in far.values()),
        "S2C": all(v["all_unflagged"] and v["rel_mismatch_max"] < EPS_F for v in s2c.values()),
    }
    return {
        "set": name,
        "n_far": len(seeds),
        "seeds_extension": cfg["extension"],
        "far": far,
        "detection": det,
        "s2c": s2c,
        "criteria": criteria,
        "pass": all(criteria.values()),
    }


def main():
    started = datetime.now(timezone.utc).isoformat()
    e_interp = _e_interp_vs_grid()
    metrics = {
        "run_manifest": {
            "code_sha": FROZEN_SHA,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "far_extension_seed_doc": "docs/design/2.8.0-far-extension-seeds.md",
            "parameter_changes": "none",
            "note_noise": (
                "S2 FAR/S2A use clean analytic force pairs per plan §5.2; "
                "amendment-3 noisy twins apply to S1, not S2 force references."
            ),
        },
        "e_interp_vs_grid": e_interp,
        "sets": {},
    }
    for name in SETS:
        metrics["sets"][name] = evaluate(name)
        print(name, metrics["sets"][name]["pass"], metrics["sets"][name]["criteria"], flush=True)
    metrics["go_no_go"] = "SHIP" if all(metrics["sets"][n]["pass"] for n in SETS) else "DROP"
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (ROOT / "docs/design/_item_s2_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"]}, indent=2))


if __name__ == "__main__":
    main()
