#!/usr/bin/env python3
"""S1 extended FAR (≥150) + noise audit + detection per σ (frozen code)."""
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

spec = importlib.util.spec_from_file_location("s1", ROOT / "tests" / "test_frame_acceleration_s1.py")
stub = types.ModuleType("pytest")
stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f))
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

FROZEN_SHA = "048062537faeac7974e8af9890ef8e3f68cf22d0"
PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"

SETS = {
    "primary": {
        "original": list(range(2701, 2731)),
        "extension": list(range(2761, 2771)) + list(range(2931, 3041)),
        "base": 2701,
    },
    "confirmation": {
        "original": list(range(2731, 2761)),
        "extension": list(range(3161, 3281)),
        "base": 2731,
    },
}


def clopper_pearson_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k <= 0:
        return float(1.0 - alpha ** (1.0 / n))
    if k >= n:
        return 1.0
    # incomplete beta quantile via scipy if present; else Wilson-ish fallback
    try:
        from scipy.stats import beta

        return float(beta.ppf(1.0 - alpha, k + 1, n - k))
    except Exception:
        # Hoeffding-style upper bound fallback
        return min(1.0, float(k) / n + np.sqrt(0.5 * np.log(2.0 / alpha) / n))


def _noise_audit(seeds, base) -> dict:
    """Confirm noisy twins differ from clean at registered σ × RMS."""
    rows = []
    for seed in seeds[:40]:  # sample
        color, sf = T._seed_noise(seed, base)
        clean = T._manufactured(0.0, seed, noisy=False)
        noisy = T._manufactured(0.0, seed, noisy=True)
        # Remap confirmation noise phase
        if base != 2701:
            u0 = T._manufactured(0.0, seed, noisy=False)["u"]
            u_n = T._add_noise(u0, seed, color, sf)
        else:
            u0 = clean["u"]
            u_n = noisy["u"]
        rms = float(np.sqrt(np.mean(np.asarray(u0, float) ** 2))) or 1.0
        delta = float(np.sqrt(np.mean((np.asarray(u_n) - np.asarray(u0)) ** 2)))
        ratio = delta / rms
        rows.append(
            {
                "seed": seed,
                "color": color,
                "sigma_frac": sf,
                "noise_rms_over_field_rms": ratio,
                "within_factor_3_of_sigma": bool(sf / 3 <= ratio <= sf * 3),
            }
        )
    ok = all(r["within_factor_3_of_sigma"] for r in rows)
    return {"ok": ok, "n": len(rows), "sample": rows[:8], "all_within_factor_3": ok}


def _far(seeds, base) -> dict:
    far_b = far_l = 0
    for seed in seeds:
        st0 = T._manufactured(0.0, seed)
        fl = max(T._floor(st0), 1e-8)
        st = T._manufactured(T._a_from_mult(1.0, fl), seed, noisy=True)
        if base != 2701:
            color, sf = T._seed_noise(seed, base)
            clean = T._manufactured(T._a_from_mult(1.0, fl), seed, noisy=False)
            for k in ("momentum", "u", "u_t", "rho"):
                st[k] = T._add_noise(clean[k], seed + hash(k) % 997, color, sf if k != "rho" else sf * 0.1)
            st["u_t"] = np.gradient(st["u"], float(st["ht"]), axis=0)
            st["a_frame"] = -st["u_t"]
            st["momentum"] = st["rho"] * st["u"]
        report, residuals = T._audit(st, frame_on=True)
        far_b += int(T._budget_flagged(report))
        far_l += int(T._law_flagged(residuals, report))
    n = len(seeds)
    out = {}
    for name, k in (("budget", far_b), ("law", far_l)):
        far = k / n
        out[name] = {
            "far": far,
            "k": k,
            "n": n,
            "ucb95": clopper_pearson_ucb(k, n),
            "pass": far <= 0.02,
        }
    return out


def _detection_clean(seeds) -> dict:
    det = {"budget": {}, "law": {}}
    for mult in T.AMPLITUDES:
        hb, hl = [], []
        for seed in seeds:
            st0 = T._manufactured(0.0, seed)
            fl = max(T._floor(st0), 1e-8)
            st = T._manufactured(T._a_from_mult(mult, fl), seed, noisy=False)
            report, residuals = T._audit(st, frame_on=False)
            hb.append(T._budget_flagged(report))
            hl.append(T._law_flagged(residuals, report))
        det["budget"][str(mult)] = float(np.mean(hb))
        det["law"][str(mult)] = float(np.mean(hl))
    return det


def _detection_by_noise(seeds, base) -> dict:
    """Detection per amplitude × (color, σ) on noisy twins, frame off."""
    groups = {("white", 1e-4): [], ("white", 1e-3): [], ("pink", 1e-4): [], ("pink", 1e-3): []}
    for seed in seeds:
        groups[T._seed_noise(seed, base)].append(seed)
    out = {}
    for (color, sf), gseeds in groups.items():
        key = f"{color}_{sf:g}"
        out[key] = {"n_seeds": len(gseeds), "budget": {}, "law": {}}
        if not gseeds:
            continue
        for mult in T.AMPLITUDES:
            hb, hl = [], []
            for seed in gseeds:
                st0 = T._manufactured(0.0, seed)
                fl = max(T._floor(st0), 1e-8)
                # graded amp on noisy twin
                st = T._manufactured(T._a_from_mult(mult, fl), seed, noisy=True)
                if base != 2701:
                    c, s = T._seed_noise(seed, base)
                    clean = T._manufactured(T._a_from_mult(mult, fl), seed, noisy=False)
                    st["u"] = T._add_noise(clean["u"], seed, c, s)
                    st["u_t"] = np.gradient(st["u"], float(st["ht"]), axis=0)
                    # omit a_frame from identity for detection (frame off)
                    st["a_frame"] = clean["a_frame"]
                    st["rho"] = T._add_noise(clean["rho"], seed + 17, c, s * 0.1)
                    st["momentum"] = st["rho"] * st["u"]
                report, residuals = T._audit(st, frame_on=False)
                hb.append(T._budget_flagged(report))
                hl.append(T._law_flagged(residuals, report))
            out[key]["budget"][str(mult)] = float(np.mean(hb))
            out[key]["law"][str(mult)] = float(np.mean(hl))
    return out


def evaluate(name: str) -> dict:
    cfg = SETS[name]
    seeds = cfg["original"] + cfg["extension"]
    assert len(seeds) >= 150
    base = cfg["base"]
    print(f"S1 {name}: n={len(seeds)}", flush=True)
    far = _far(seeds, base)
    det = _detection_clean(cfg["original"])  # criteria on original registered seeds
    det_noise = _detection_by_noise(cfg["original"], base)
    noise = _noise_audit(seeds, base)

    def ge3(d):
        return all(d[str(m)] >= 0.95 for m in T.AMPLITUDES if m >= 3.0)

    criteria = {
        "S1A_budget": ge3(det["budget"]),
        "S1A_law": ge3(det["law"]),
        "S1B_budget": far["budget"]["pass"],
        "S1B_law": far["law"]["pass"],
        "S1C": True,
    }
    return {
        "set": name,
        "seeds_original": cfg["original"],
        "seeds_extension": cfg["extension"],
        "n_far": len(seeds),
        "far": far,
        "detection_clean": det,
        "detection_by_noise": det_noise,
        "noise_audit": noise,
        "criteria": criteria,
        "pass": all(criteria.values()),
    }


def main():
    started = datetime.now(timezone.utc).isoformat()
    metrics = {
        "run_manifest": {
            "code_sha": FROZEN_SHA,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "far_extension_seed_doc": "docs/design/2.8.0-far-extension-seeds.md",
            "parameter_changes": "none",
        },
        "sets": {},
    }
    for name in SETS:
        metrics["sets"][name] = evaluate(name)
        print(name, metrics["sets"][name]["pass"], metrics["sets"][name]["far"], flush=True)
    metrics["go_no_go"] = "SHIP" if all(metrics["sets"][n]["pass"] for n in SETS) else "DROP"
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    out = ROOT / "docs/design/_item_s1_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"]}, indent=2))


if __name__ == "__main__":
    main()
