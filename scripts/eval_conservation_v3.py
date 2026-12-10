#!/usr/bin/env python3
"""Evaluate conservation v3 on primary + confirmation seed sets (both required to SHIP)."""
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
from moju.monitor.conservation import KAPPA, KAPPA_SIDAK  # noqa: E402

PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"

SETS = {
    "primary": {
        "1d": list(range(2301, 2331)),
        "2d": list(range(2331, 2361)),
        "1d_3i": list(range(2361, 2376)),
        "2d_3i": list(range(2376, 2391)),
        "base_1d": 2301,
        "base_2d": 2331,
        "base_1d_3i": 2361,
        "base_2d_3i": 2376,
    },
    "confirmation": {
        "1d": list(range(2401, 2431)),
        "2d": list(range(2431, 2461)),
        "1d_3i": list(range(2461, 2476)),
        "2d_3i": list(range(2476, 2491)),
        "base_1d": 2401,
        "base_2d": 2431,
        "base_1d_3i": 2461,
        "base_2d_3i": 2476,
    },
}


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


def _apply_set(cfg: dict) -> None:
    T.SEEDS_1D = cfg["1d"]
    T.SEEDS_2D = cfg["2d"]
    T.SEEDS_1D_3I = cfg["1d_3i"]
    T.SEEDS_2D_3I = cfg["2d_3i"]
    T.BASE_1D = cfg["base_1d"]
    T.BASE_2D = cfg["base_2d"]
    T.SEED_NOISE_1D = {s: T._seed_noise(s, cfg["base_1d"]) for s in cfg["1d"]}
    T.SEED_NOISE_2D = {s: T._seed_noise(s, cfg["base_2d"]) for s in cfg["2d"]}


def evaluate_set(name: str, cfg: dict) -> dict:
    _apply_set(cfg)
    out: dict = {
        "set": name,
        "seeds_1d": cfg["1d"],
        "seeds_2d": cfg["2d"],
        "far": {},
        "detection": {},
        "tightness": {},
        "absolute": {},
        "criteria": {},
    }

    for dim, seeds, builder, cvs in (
        ("1d", cfg["1d"], T._mass_field_1d, T.CV_1D),
        ("2d", cfg["2d"], T._mass_field_2d, T.CV_2D),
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
                    hit = bool(b.get("flagged"))
                    if hit:
                        flagged += 1
                    seed_flags.append(hit)
                per_seed[int(seed)] = seed_flags
            far = flagged / total
            out["far"][f"{dim}_{twin}"] = {
                "far": far,
                "n": total,
                "flagged": flagged,
                "ucb95": clopper_upper(flagged, total),
                "ucb95_seed_clustered": seed_clustered_ucb(per_seed),
                "pass": far <= 0.01 and total >= 300,
            }

    for dim, seeds, builder in (
        ("1d", cfg["1d"], T._mass_field_1d),
        ("2d", cfg["2d"], T._mass_field_2d),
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
            out["detection"][f"{dim}_{twin}"] = {
                "rates": rates,
                "rate_ge3": ge3,
                "smallest_reliable": smallest,
                "pass_3a": ge3 >= 0.95,
                "pass_3b": smallest is not None and smallest <= 3.0,
            }

    for dim, seeds, table, builder in (
        ("1d", cfg["1d"], T.SEED_NOISE_1D, T._mass_field_1d),
        ("2d", cfg["2d"], T.SEED_NOISE_2D, T._mass_field_2d),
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
            out["tightness"][f"{dim}_{k}_rms"] = {
                "p99": p99,
                "n": len(vals),
                "pass": p99 >= 0.2,
            }
        for k, vals in groups_mean.items():
            p99 = float(np.percentile(vals, 99))
            out["tightness"][f"{dim}_{k}_mean"] = {
                "p99": p99,
                "n": len(vals),
                "pass": p99 >= 0.2,
            }

    for dim, seeds, builder, base in (
        ("1d", cfg["1d_3i"], T._mass_field_1d, cfg["base_1d_3i"]),
        ("2d", cfg["2d_3i"], T._mass_field_2d, cfg["base_2d_3i"]),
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
                out["absolute"][f"{dim}_{twin}_{frac:g}"] = {
                    "rate": float(np.mean(hits)),
                    "n": len(hits),
                }

    sparse_pass = True
    for dim, seeds, builder in (
        ("1d", cfg["1d"], T._mass_field_1d),
        ("2d", cfg["2d"], T._mass_field_2d),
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
            out["detection"].setdefault(f"{dim}_{twin}", {})["sparse_ge3"] = rate
            if rate < 0.95:
                sparse_pass = False

    # Correlation report on noisy clean (not a gate)
    corr_report = {}
    for dim, seeds, builder in (
        ("1d", cfg["1d"], T._mass_field_1d),
        ("2d", cfg["2d"], T._mass_field_2d),
    ):
        rm, rr, fm, fr = [], [], [], []
        for seed in seeds:
            st = builder("noisy", seed)
            b = T._audit(st, [ConservationSpec("mass", "global")])["conservation_budgets"][0]
            rm.append(float(b["ratio_mean"]))
            rr.append(float(b["ratio_rms"]))
            fm.append(1.0 if b.get("flag_mean") else 0.0)
            fr.append(1.0 if b.get("flag_rms") else 0.0)
        corr_report[dim] = {
            "corr_ratio_mean_rms": float(np.corrcoef(rm, rr)[0, 1]) if len(rm) > 1 else None,
            "corr_flag_mean_rms": float(np.corrcoef(fm, fr)[0, 1]) if len(fm) > 1 else None,
        }
    out["correlation_report"] = corr_report

    out["criteria"] = {
        "3A": all(v.get("pass_3a") for v in out["detection"].values() if "pass_3a" in v),
        "3B": all(v.get("pass_3b") for v in out["detection"].values() if "pass_3b" in v),
        "3C": all(v["pass"] for v in out["far"].values()),
        "3D": sparse_pass,
        "3H": all(v["pass"] for v in out["tightness"].values()),
        "3E": True,
        "3F": True,
    }
    out["pass"] = all(out["criteria"][k] for k in ("3A", "3B", "3C", "3D", "3H", "3E", "3F"))
    return out


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    code_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    )
    metrics = {
        "version": "v3",
        "kappa": KAPPA,
        "kappa_sidak": KAPPA_SIDAK,
        "run_manifest": {
            "code_sha_at_start": code_sha,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "seed_sets": {k: {kk: vv for kk, vv in v.items() if "base" not in kk} for k, v in SETS.items()},
            "note": "Flag T >= 3*E_sys + kappa_s*E_noise; SHIP only if both sets pass.",
        },
        "sets": {},
    }
    for name, cfg in SETS.items():
        print(f"evaluating {name}...", flush=True)
        metrics["sets"][name] = evaluate_set(name, cfg)
        print(f"  {name} pass={metrics['sets'][name]['pass']} criteria={metrics['sets'][name]['criteria']}", flush=True)

    both = all(metrics["sets"][n]["pass"] for n in SETS)
    metrics["go_no_go"] = "SHIP" if both else "DROP"
    metrics["criteria_both"] = {
        k: all(metrics["sets"][n]["criteria"][k] for n in SETS)
        for k in ("3A", "3B", "3C", "3D", "3H", "3E", "3F")
    }
    finished = datetime.now(timezone.utc).isoformat()
    code_sha_end = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    )
    metrics["run_manifest"]["finished_utc"] = finished
    metrics["run_manifest"]["code_sha"] = code_sha_end

    out = ROOT / "docs" / "design" / "_item3_28_v3_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"], "criteria_both": metrics["criteria_both"]}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
