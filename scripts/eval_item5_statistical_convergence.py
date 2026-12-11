#!/usr/bin/env python3
"""2.10.0 Item 5 — StatisticalConvergenceSpec gate (amendment 5-R)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import ResidualEngine, StatisticalConvergenceSpec, audit

OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.10.0"
FIG.mkdir(parents=True, exist_ok=True)

# Amendment 5-R seeds
PRIMARY = list(range(11001, 11061))
CONFIRM = list(range(11061, 11121))
N_CHOICES = (2048, 8192, 32768, 65536)  # ~8, 32, 128, 256 shedding cycles @ 256 samp/cyc
TRUE_MEAN = 1.5


def _N(seed: int, base: int) -> int:
    return N_CHOICES[(seed - base) % 4]


def _run(q: np.ndarray, **kw) -> dict:
    spec = StatisticalConvergenceSpec(series=q, name="q", **kw)
    eng = ResidualEngine(laws=[], statistical_convergence_specs=[spec])
    state = {"q": q, "ht": 1.0, "t": np.arange(q.size, dtype=float)}
    res = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=res)["statistical_convergence_reports"][0]


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(size=n)
    f = np.fft.rfftfreq(n)
    scale = np.ones_like(f)
    scale[1:] = 1.0 / np.sqrt(np.maximum(f[1:], f[1]))
    y = np.fft.irfft(np.fft.rfft(w) * scale, n=n)
    return y / (np.std(y) + 1e-30)


def fixture_stat(seed: int, base: int) -> dict:
    n = _N(seed, base)
    rng = np.random.default_rng(seed)
    q = TRUE_MEAN + 0.05 * rng.normal(size=n)
    return {"q": q, "class": "STAT", "true_mean": TRUE_MEAN, "expect": "Settled", "kw": {}, "N": n}


def fixture_stat0(seed: int, base: int) -> dict:
    """Zero-mean stationary; four subtypes (5-R)."""
    n = _N(seed, base)
    rng = np.random.default_rng(seed)
    kind = (seed - base) % 4
    t = np.arange(n, dtype=float)
    if kind == 0:
        # white noise
        q = rng.normal(size=n)
    elif kind == 1:
        # filtered / coloured noise
        q = _pink(n, rng)
    elif kind == 2:
        # non-integer cycles + random phase (not window-aligned)
        cycles = 3.7 + 0.3 * ((seed % 7) / 6.0)  # non-integer
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        q = 0.10 * np.sin(2.0 * np.pi * cycles * t / n + phase)
    else:
        # sinusoid + noise
        cycles = 5.3 + 0.4 * ((seed % 5) / 4.0)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        q = 0.10 * np.sin(2.0 * np.pi * cycles * t / n + phase) + 0.02 * rng.normal(size=n)
    q = q - float(np.mean(q))
    return {
        "q": q,
        "class": "STAT0",
        "true_mean": 0.0,
        "expect": "Settled",
        "kw": {},
        "N": n,
        "subtype": ("white", "filtered", "nonint_sin", "sin_noise")[kind],
    }


def fixture_tran(seed: int, base: int) -> dict:
    n = _N(seed, base)
    t = np.arange(n)
    ramp = np.clip(t / (0.25 * n), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    q = ramp * TRUE_MEAN + 0.02 * rng.normal(size=n)
    return {"q": q, "class": "TRAN", "true_mean": TRUE_MEAN, "expect": "Settled", "kw": {}, "N": n}


def fixture_tran_short(seed: int, base: int) -> dict:
    n = _N(seed, base)
    t = np.arange(n)
    ramp = np.clip(t / (0.95 * n), 0.0, 1.0)
    q = ramp * TRUE_MEAN
    return {
        "q": q,
        "class": "TRAN_SHORT",
        "true_mean": TRUE_MEAN,
        "expect": "Not assessable",
        "kw": {"t_range": (0.0, 0.30 * (n - 1))},
        "N": n,
    }


def fixture_drift(seed: int, base: int) -> dict:
    n = _N(seed, base)
    t = np.linspace(0.0, 1.0, n)
    rng = np.random.default_rng(seed)
    q = TRUE_MEAN + 0.8 * t + 0.02 * rng.normal(size=n)
    return {"q": q, "class": "DRIFT", "true_mean": None, "expect": "Unsettled", "kw": {}, "N": n}


def fixture_sw(seed: int, base: int) -> dict:
    n = _N(seed, base)
    rng = np.random.default_rng(seed)
    q = np.zeros(n)
    block = max(n // 8, 1)
    level = 1.0
    for i in range(0, n, block):
        q[i : i + block] = level
        level *= -1.0
    q = q + 0.02 * rng.normal(size=n)
    return {"q": q, "class": "SW", "true_mean": None, "expect": "Switching", "kw": {}, "N": n}


def fixture_noise(seed: int, base: int) -> dict:
    n = _N(seed, base)
    rng = np.random.default_rng(seed)
    y = _pink(n, rng)
    return {"q": y, "class": "NOISE", "true_mean": 0.0, "expect": None, "kw": {}, "N": n}


BUILDERS = {
    "STAT": fixture_stat,
    "STAT0": fixture_stat0,
    "TRAN": fixture_tran,
    "TRAN_SHORT": fixture_tran_short,
    "DRIFT": fixture_drift,
    "SW": fixture_sw,
    "NOISE": fixture_noise,
}


def _in_interval(true: float, mean: float, half: float) -> bool:
    return bool(np.isfinite(mean) and np.isfinite(half) and abs(true - mean) <= half)


def _aggregate(seeds, base: int) -> dict:
    classes = list(BUILDERS.keys())
    by = {c: [] for c in classes}
    for i, s in enumerate(seeds):
        by[classes[i % len(classes)]].append(s)

    per = {}
    for cls, builder in BUILDERS.items():
        rows = []
        for seed in by[cls]:
            fx = builder(seed, base)
            rep = _run(fx["q"], **(fx.get("kw") or {}))
            rows.append({"seed": seed, "rep": rep, "fx": fx})
        per[cls] = rows

    def rate(cls, expect):
        rs = per[cls]
        return float(np.mean([r["rep"]["verdict"] == expect for r in rs])) if rs else 0.0

    c1_parts = {
        "STAT": rate("STAT", "Settled"),
        "STAT0": rate("STAT0", "Settled"),
        "DRIFT": rate("DRIFT", "Unsettled"),
        "SW": rate("SW", "Switching"),
    }
    c1 = float(np.mean(list(c1_parts.values())))

    def cov(cls):
        hits = []
        for r in per[cls]:
            rep = r["rep"]
            if rep.get("verdict") == "Not assessable":
                hits.append(False)
                continue
            hits.append(_in_interval(r["fx"]["true_mean"], rep["mean"], rep["error_half_width"]))
        n = len(hits)
        floor = 0.90 - 2.0 * np.sqrt(0.9 * 0.1 / max(n, 1))
        ceil = 0.90 + 2.0 * np.sqrt(0.9 * 0.1 / max(n, 1))
        rate_h = float(np.mean(hits)) if hits else 0.0
        return rate_h, floor, ceil, floor <= rate_h <= ceil

    cov_stat = cov("STAT")
    cov_stat0 = cov("STAT0")
    c2 = cov_stat[3] and cov_stat0[3]

    false = []
    for cls in ("DRIFT", "SW"):
        for r in per[cls]:
            false.append(r["rep"]["verdict"] == "Settled")
    c3_rate = float(np.mean(false)) if false else 0.0

    c4_tran = rate("TRAN", "Settled")
    c4_short = rate("TRAN_SHORT", "Not assessable")
    c4 = (c4_tran >= 0.90) and (c4_short >= 0.90)

    criteria = {
        "C1": {"pass": c1 >= 0.90, "measured": c1, "parts": c1_parts},
        "C2": {
            "pass": bool(c2),
            "STAT": {"coverage": cov_stat[0], "floor": cov_stat[1], "ceil": cov_stat[2]},
            "STAT0": {"coverage": cov_stat0[0], "floor": cov_stat0[1], "ceil": cov_stat0[2]},
        },
        "C3": {"pass": c3_rate <= 0.05, "false_settled_rate": c3_rate},
        "C4": {"pass": c4, "TRAN_Settled": c4_tran, "TRAN_SHORT_NA": c4_short},
    }
    ship = all(c["pass"] for c in criteria.values())
    n_hist = {}
    for cls in classes:
        for r in per[cls]:
            n_hist[r["fx"]["N"]] = n_hist.get(r["fx"]["N"], 0) + 1
    return {
        "criteria": criteria,
        "go_no_go": "SHIP" if ship else "DROP",
        "N_histogram": n_hist,
        "stat0_subtypes": {
            r["fx"].get("subtype"): r["rep"]["verdict"] for r in per["STAT0"]
        },
    }


def main():
    t0 = time.time()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    started = datetime.now(timezone.utc).isoformat()
    primary = _aggregate(PRIMARY, 11001)
    confirm = _aggregate(CONFIRM, 11061)
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "amendment": "5-R",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": time.time() - t0,
        "seeds": {"primary": "11001–11060", "confirmation": "11061–11120"},
        "primary": primary,
        "confirmation": confirm,
        "go_no_go": "SHIP" if ship else "DROP",
    }
    (OUT / "_item5_210_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    labels = ["C1", "C2", "C3", "C4"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=160)
    ax.bar(x - 0.18, [1 if primary["criteria"][k]["pass"] else 0 for k in labels], 0.36, label="primary", color="#2c5f7c")
    ax.bar(x + 0.18, [1 if confirm["criteria"][k]["pass"] else 0 for k in labels], 0.36, label="confirmation", color="#b86b3d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("2.10.0 Item 5 — statistical convergence (5-R)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "item5_statistical_convergence_gates.png")
    fig.savefig(FIG / "item5_statistical_convergence_gates.pdf")
    plt.close(fig)
    print(json.dumps({"go_no_go": metrics["go_no_go"], "code_sha": code_sha, "primary": primary["criteria"], "confirmation": confirm["criteria"]}, indent=2, default=float))
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
