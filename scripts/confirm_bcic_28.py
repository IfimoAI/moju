#!/usr/bin/env python3
"""Confirmation evaluation for BC/IC (#75) on fresh seeds. Frozen code: 70f0292."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util
import types

spec = importlib.util.spec_from_file_location(
    "bcic_sec", ROOT / "tests" / "test_boundary_ic_section2.py"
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

from moju.monitor import (  # noqa: E402
    BoundarySpec,
    InitialConditionSpec,
    admissibility_level,
)

# Fresh confirmation seeds (listed before run)
SEEDS = list(range(1831, 1861))
BASE = 1831
SEED_NOISE = {}
for i, seed in enumerate(SEEDS):
    phase = i % 4
    if phase == 0:
        SEED_NOISE[seed] = ("white", 1e-4)
    elif phase == 1:
        SEED_NOISE[seed] = ("white", 1e-3)
    elif phase == 2:
        SEED_NOISE[seed] = ("pink", 1e-4)
    else:
        SEED_NOISE[seed] = ("pink", 1e-3)

T.SEEDS = SEEDS
T.SEED_NOISE = SEED_NOISE


def _surrogate_noise_confirm(
    field,
    seed,
    *,
    color=None,
    sigma_frac=None,
):
    """Same as test helper; map unknown seeds into confirmation range 1831–1860."""
    if color is None or sigma_frac is None:
        primary = int(seed)
        if primary not in SEED_NOISE:
            primary = BASE + (abs(int(seed)) % 30)
        color, sigma_frac = SEED_NOISE[primary]
    rng = np.random.default_rng(int(seed))
    arr = np.asarray(field, dtype=float)
    rms = float(np.sqrt(np.mean(arr**2))) or 1.0
    white = rng.normal(0.0, float(sigma_frac) * rms, size=arr.shape)
    if color == "white":
        return white
    pink = np.cumsum(white, axis=-1)
    s = float(np.std(pink)) or 1.0
    w = float(np.std(white)) or 1.0
    return pink * (w / s)


T._surrogate_noise = _surrogate_noise_confirm


def clopper_upper(k: int, n: int, alpha: float = 0.05) -> float:
    return T._clopper_pearson_upper(k, n, alpha)


def far_for_twin(twin: str) -> dict:
    flagged_units = 0
    total_units = 0
    by_kind: dict = {}
    for seed in SEEDS:
        st = T._dirichlet_field(twin, seed)
        report = T._audit_bc(
            st,
            [
                BoundarySpec("dirichlet", "left", 0.0, state_key="u"),
                BoundarySpec("dirichlet", "right", 0.0, state_key="u"),
            ],
            [InitialConditionSpec("u", st["u_ic"], t0=0.0)],
        )
        for k in T._bc_keys(report):
            hit = T._is_flagged(report["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(T._kind_of_key(k), []).append(hit)

        st_n = T._neumann_field(twin, seed)
        report_n = T._audit_bc(
            st_n,
            [
                BoundarySpec("neumann", "left", 0.0, state_key="u"),
                BoundarySpec("neumann", "right", 0.0, state_key="u"),
            ],
        )
        for k in T._bc_keys(report_n):
            hit = T._is_flagged(report_n["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(T._kind_of_key(k), []).append(hit)

        st_p = T._periodic_field(twin, seed)
        report_p = T._audit_bc(st_p, [BoundarySpec("periodic", "left", 0.0, state_key="u")])
        for k in T._bc_keys(report_p):
            hit = T._is_flagged(report_p["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(T._kind_of_key(k), []).append(hit)

        st_s = T._noslip_field(twin, seed)
        report_s = T._audit_bc(st_s, [BoundarySpec("noslip", "left", 0.0, state_key="u")])
        for k in T._bc_keys(report_s):
            hit = T._is_flagged(report_s["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(T._kind_of_key(k), []).append(hit)

    far = flagged_units / total_units
    return {
        "far": far,
        "flagged": flagged_units,
        "n": total_units,
        "ucb95": clopper_upper(flagged_units, total_units),
        "pass": far <= 0.02 and total_units >= 150,
        "by_kind": {
            k: {
                "far": float(np.mean(v)),
                "n": len(v),
                "flagged": int(np.sum(v)),
                "ucb95": clopper_upper(int(np.sum(v)), len(v)),
            }
            for k, v in by_kind.items()
        },
    }


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    code_sha = "70f02928352eb2d72392e9d84f69d4a737b4638a"
    plan_sha = "f6a8008c6dacf1e33b364f175cca63fbd7bf2a17"

    metrics: dict = {
        "confirmation": True,
        "run_manifest": {
            "code_sha": code_sha,
            "plan_sha": plan_sha,
            "started_utc": started,
            "seeds": SEEDS,
            "seed_base": BASE,
            "phase_rule": "(seed-1831)%4 → white/1e-4, white/1e-3, pink/1e-4, pink/1e-3",
            "note": "Frozen library code; confirmation seeds only. No parameter changes.",
        },
        "far": {},
        "detection": {},
        "criteria": {},
    }

    for twin in ("analytic", "fd", "noisy"):
        metrics["far"][twin] = far_for_twin(twin)

    for twin in ("analytic", "fd", "noisy"):
        stats = T._detection_suite(twin)
        metrics["detection"][twin] = {
            **stats,
            "pass_2a": stats["det_ge3"] >= 0.95,
            "pass_2b": stats["det_1x"] >= 0.80,
            "pass_2d": stats["loc"] >= 0.90,
            "pass_2f": stats["tax"] >= 1.0 - 1e-12,
        }

    # 2E: defaults
    state = T._dirichlet_field("analytic", SEEDS[0])
    eng = T._engine()
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    from moju.monitor import audit

    report = audit(eng.log, last_residual_dict=residuals)
    pass_2e = (
        "boundary_conditions" not in (report.get("per_category") or {})
        and "initial_conditions" not in (report.get("per_category") or {})
    )

    # Opt-in affects overall
    st = T._inject_dirichlet(T._dirichlet_field("analytic", SEEDS[0]), "left", 10.0 * T.EPS_REF)
    report_f = T._audit_bc(
        st,
        [
            BoundarySpec("dirichlet", "left", 0.0, state_key="u"),
            BoundarySpec("dirichlet", "right", 0.0, state_key="u"),
        ],
    )
    opt_in_ok = (
        "boundary_conditions" in report_f["per_category"]
        and report_f["overall_admissibility_level"] != "High Admissibility"
        and admissibility_level(report_f["per_category"]["boundary_conditions"])
        != "High Admissibility"
    )

    metrics["criteria"] = {
        "2A": all(v["pass_2a"] for v in metrics["detection"].values()),
        "2B": all(v["pass_2b"] for v in metrics["detection"].values()),
        "2C": all(v["pass"] for v in metrics["far"].values()),
        "2D": all(v["pass_2d"] for v in metrics["detection"].values()),
        "2E": bool(pass_2e),
        "2F": all(v["pass_2f"] for v in metrics["detection"].values()) and opt_in_ok,
    }
    metrics["go_no_go"] = (
        "SHIP" if all(metrics["criteria"].values()) else "DROP"
    )
    finished = datetime.now(timezone.utc).isoformat()
    metrics["run_manifest"]["finished_utc"] = finished

    out = ROOT / "docs" / "design" / "_item2_28_confirmation_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"], "criteria": metrics["criteria"]}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
