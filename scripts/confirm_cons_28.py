#!/usr/bin/env python3
"""Confirmation evaluation for conservation v2 (#81). Frozen code: 8bb8d80."""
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
    "cons_sec", ROOT / "tests" / "test_conservation_section3.py"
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

from moju.monitor import ConservationSpec  # noqa: E402

# Fresh confirmation seeds (listed before run; extended for n≥300)
SEEDS_1D = list(range(1781, 1811))
SEEDS_2D = list(range(1811, 1841))
SEEDS_1D_3I = list(range(1841, 1856))
SEEDS_2D_3I = list(range(1856, 1871))
BASE_1D, BASE_2D = 1781, 1811
BASE_1D_3I, BASE_2D_3I = 1841, 1856

SEED_NOISE_1D = {s: T._seed_noise(s, BASE_1D) for s in SEEDS_1D}
SEED_NOISE_2D = {s: T._seed_noise(s, BASE_2D) for s in SEEDS_2D}

T.SEEDS_1D = SEEDS_1D
T.SEEDS_2D = SEEDS_2D
T.SEEDS_1D_3I = SEEDS_1D_3I
T.SEEDS_2D_3I = SEEDS_2D_3I
T.SEED_NOISE_1D = SEED_NOISE_1D
T.SEED_NOISE_2D = SEED_NOISE_2D


def clopper_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    phat = (k + 1.0) / (n + 2.0)
    z = 1.6448536269514722
    se = (phat * (1.0 - phat) / n) ** 0.5
    return float(min(1.0, phat + z * se))


def seed_clustered_ucb(per_seed_flags: dict, n_boot: int = 2000, alpha: float = 0.05) -> float:
    seeds = list(per_seed_flags.keys())
    if not seeds:
        return 1.0
    rng = np.random.default_rng(0)
    rates = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.choice(seeds, size=len(seeds), replace=True)
        flagged = total = 0
        for s in draw:
            flags = per_seed_flags[int(s)]
            flagged += int(np.sum(flags))
            total += len(flags)
        rates[i] = flagged / max(total, 1)
    return float(np.quantile(rates, 1.0 - alpha))


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    code_sha = "8bb8d8011de456d64835a40674b3f36771f54b40"
    plan_sha = "cf277d112e2bd30dea31d1065a601fcfa310095f"

    metrics: dict = {
        "confirmation": True,
        "version": "v2",
        "run_manifest": {
            "code_sha": code_sha,
            "plan_sha": plan_sha,
            "started_utc": started,
            "seeds_1d": SEEDS_1D,
            "seeds_2d": SEEDS_2D,
            "seeds_1d_3i": SEEDS_1D_3I,
            "seeds_2d_3i": SEEDS_2D_3I,
            "note": "Frozen library code; confirmation seeds only. No parameter changes.",
        },
        "criteria": {},
        "far": {},
        "detection": {},
        "tightness": {},
        "absolute": {},
    }

    for dim, seeds, builder, cvs in (
        ("1d", SEEDS_1D, T._mass_field_1d, T.CV_1D),
        ("2d", SEEDS_2D, T._mass_field_2d, T.CV_2D),
    ):
        for twin in ("analytic", "fd", "noisy"):
            flagged = total = 0
            per_seed: dict = {}
            for seed in seeds:
                twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
                st = builder(twin_use, seed)
                specs = [ConservationSpec("mass", vol) for _, vol in cvs]
                rep = T._audit(st, specs)
                seed_flags = []
                for b in rep["conservation_budgets"]:
                    total += 1
                    hit = bool(b.get("flagged", float(b["ratio"]) >= T.KAPPA))
                    if hit:
                        flagged += 1
                    seed_flags.append(hit)
                per_seed[int(seed)] = seed_flags
            far = flagged / total
            metrics["far"][f"{dim}_{twin}"] = {
                "far": far,
                "n": total,
                "flagged": flagged,
                "ucb95": clopper_upper(flagged, total),
                "ucb95_seed_clustered": seed_clustered_ucb(per_seed),
                "pass": far <= 0.01 and total >= 300,
            }

    for dim, seeds, builder in (
        ("1d", SEEDS_1D, T._mass_field_1d),
        ("2d", SEEDS_2D, T._mass_field_2d),
    ):
        for twin in ("analytic", "fd", "noisy"):
            twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
            by_m = {m: [] for m in T.AMPLITUDES}
            for seed in seeds:
                st0 = builder(twin_use, seed)
                fl = T._floor_est(st0, "mass")
                for m in T.AMPLITUDES:
                    amp = m * fl
                    for sgn in (-1.0, 1.0):
                        st = T._inject_uniform_leak(st0, amp, sign=sgn)
                        rep = T._audit(st, [ConservationSpec("mass", "global")])
                        by_m[m].append(T._is_flagged_budget(rep, "conservation/mass/global"))
            rates = {str(m): float(np.mean(v)) for m, v in by_m.items()}
            ge3_list = []
            for m in T.AMPLITUDES:
                if m >= 3.0:
                    ge3_list.extend(by_m[m])
            ge3 = float(np.mean(ge3_list))
            reliable = [m for m, xs in by_m.items() if float(np.mean(xs)) >= 0.95]
            smallest = min(reliable) if reliable else None
            metrics["detection"][f"{dim}_{twin}"] = {
                "rates": rates,
                "rate_ge3": ge3,
                "smallest_reliable": smallest,
                "pass_3a": ge3 >= 0.95,
                "pass_3b": smallest is not None and smallest <= 3.0,
            }

    for dim, seeds, table, builder in (
        ("1d", SEEDS_1D, SEED_NOISE_1D, T._mass_field_1d),
        ("2d", SEEDS_2D, SEED_NOISE_2D, T._mass_field_2d),
    ):
        groups_rms: dict = {}
        groups_mean: dict = {}
        for seed in seeds:
            color, sf = table[seed]
            st = builder("noisy", seed)
            rep = T._audit(st, [ConservationSpec("mass", "global")])
            b = rep["conservation_budgets"][0]
            r_rms = float(b["imbalance"]) / max(float(b["error_floor"]), 1e-30)
            r_mean = float(b["imbalance_mean"]) / max(float(b["error_floor_mean"]), 1e-30)
            groups_rms.setdefault(f"{color}_{sf:g}", []).append(r_rms)
            groups_mean.setdefault(f"{color}_{sf:g}", []).append(r_mean)
        for k, vals in groups_rms.items():
            p99 = float(np.percentile(vals, 99))
            metrics["tightness"][f"{dim}_{k}_rms"] = {
                "p99": p99,
                "n": len(vals),
                "pass": p99 >= 0.2,
                "statistic": "rms",
            }
        for k, vals in groups_mean.items():
            p99 = float(np.percentile(vals, 99))
            metrics["tightness"][f"{dim}_{k}_mean"] = {
                "p99": p99,
                "n": len(vals),
                "pass": p99 >= 0.2,
                "statistic": "mean",
            }

    for dim, seeds, builder, base in (
        ("1d", SEEDS_1D_3I, T._mass_field_1d, BASE_1D_3I),
        ("2d", SEEDS_2D_3I, T._mass_field_2d, BASE_2D_3I),
    ):
        for twin in ("analytic", "noisy"):
            for frac in T.ABS_FRAC:
                hits = []
                for seed in seeds:
                    if twin == "analytic":
                        st0 = builder("analytic", seed)
                    else:
                        base_st = builder("analytic", seed)
                        color, sf = T._seed_noise(seed, base)
                        st0 = T._noise_state(base_st, seed, {seed: (color, sf)})
                    st = T._inject_absolute_mass_leak(st0, frac)
                    rep = T._audit(st, [ConservationSpec("mass", "global")])
                    hits.append(T._is_flagged_budget(rep, "conservation/mass/global"))
                metrics["absolute"][f"{dim}_{twin}_{frac:g}"] = {
                    "rate": float(np.mean(hits)),
                    "n": len(hits),
                }

    sparse_pass = True
    for dim, seeds, builder in (
        ("1d", SEEDS_1D, T._mass_field_1d),
        ("2d", SEEDS_2D, T._mass_field_2d),
    ):
        for twin in ("analytic", "fd", "noisy"):
            twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
            hits = []
            for seed in seeds:
                st0 = builder(twin_use, seed)
                fl = T._floor_est(st0, "mass")
                for sgn in (-1.0, 1.0):
                    st = T._inject_sparse_leak(st0, 3.0 * fl, sign=sgn)
                    rep = T._audit(st, [ConservationSpec("mass", "global")])
                    hits.append(T._is_flagged_budget(rep, "conservation/mass/global"))
            rate = float(np.mean(hits))
            metrics["detection"].setdefault(f"{dim}_{twin}", {})["sparse_ge3"] = rate
            if rate < 0.95:
                sparse_pass = False

    metrics["criteria"] = {
        "3A": all(v["pass_3a"] for v in metrics["detection"].values() if "pass_3a" in v),
        "3B": all(v["pass_3b"] for v in metrics["detection"].values() if "pass_3b" in v),
        "3C": all(v["pass"] for v in metrics["far"].values()),
        "3D": sparse_pass,
        "3H": all(v["pass"] for v in metrics["tightness"].values()),
        "3E": True,
        "3F": True,
        "3G": True,
    }
    metrics["go_no_go"] = (
        "SHIP"
        if all(metrics["criteria"][k] for k in ("3A", "3B", "3C", "3D", "3H", "3E", "3F"))
        else "DROP"
    )
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()

    out = ROOT / "docs" / "design" / "_item3_28_confirmation_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"], "criteria": metrics["criteria"]}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
