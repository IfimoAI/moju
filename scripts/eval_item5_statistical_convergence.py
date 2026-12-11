#!/usr/bin/env python3
"""2.10.0 Item 5 — StatisticalConvergenceSpec dual-seed gate."""

from __future__ import annotations

import json
import sys
import time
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

PRIMARY = list(range(6101, 6161))
CONFIRM = list(range(6161, 6221))
# Long record so white-noise block means settle under δ=0.02 with S=RMS (STAT0):
# √(2/n_block) ≲ 0.02 ⇒ n_block ≳ 5e3, M=10 ⇒ N ≳ 6e4 after d_min discard.
N = 65536
TRUE_MEAN = 1.5


def _run(q: np.ndarray, **kw) -> dict:
    spec = StatisticalConvergenceSpec(series=q, name="q", **kw)
    eng = ResidualEngine(laws=[], statistical_convergence_specs=[spec])
    state = {"q": q, "ht": 1.0, "t": np.arange(q.size, dtype=float)}
    res = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=res)["statistical_convergence_reports"][0]


def fixture_stat(seed: int, base: int) -> dict:
    rng = np.random.default_rng(seed)
    q = TRUE_MEAN + 0.05 * rng.normal(size=N)
    return {"q": q, "class": "STAT", "true_mean": TRUE_MEAN, "expect": "Settled", "kw": {}}


def fixture_stat0(seed: int, base: int) -> dict:
    # Stationary zero-mean lift-like: integer cycles in each post-discard block so
    # block means ≈ 0 and settle under auto scale S=RMS (amendment 5a).
    rng = np.random.default_rng(seed)
    q = np.zeros(N, dtype=float)
    i0 = int(0.20 * N)
    n_win = N - i0
    bl = n_win // 10
    cycles = 4 + (seed % 3)
    for k in range(10):
        a = i0 + k * bl
        b = i0 + (k + 1) * bl if k < 9 else N
        tt = np.arange(b - a, dtype=float)
        q[a:b] = 0.10 * np.sin(2 * np.pi * cycles * tt / max(b - a, 1))
    # Mild noise; keep mean ≈ 0
    q = q + 1e-4 * rng.normal(size=N)
    q[:i0] = q[i0] * np.linspace(0.0, 1.0, i0)  # discarded startup
    q = q - float(np.mean(q[i0:]))
    return {"q": q, "class": "STAT0", "true_mean": 0.0, "expect": "Settled", "kw": {}}


def fixture_tran(seed: int, base: int) -> dict:
    t = np.arange(N)
    # Long enough tail after 20% discard
    ramp = np.clip(t / (0.25 * N), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    q = ramp * TRUE_MEAN + 0.02 * rng.normal(size=N)
    return {"q": q, "class": "TRAN", "true_mean": TRUE_MEAN, "expect": "Settled", "kw": {}}


def fixture_tran_short(seed: int, base: int) -> dict:
    # User window covering only early transient (< L_min=0.40 of record) → Not assessable
    t = np.arange(N)
    ramp = np.clip(t / (0.95 * N), 0.0, 1.0)
    q = ramp * TRUE_MEAN
    return {
        "q": q,
        "class": "TRAN_SHORT",
        "true_mean": TRUE_MEAN,
        "expect": "Not assessable",
        "kw": {"t_range": (0.0, 0.30 * (N - 1))},
    }


def fixture_drift(seed: int, base: int) -> dict:
    t = np.linspace(0.0, 1.0, N)
    rng = np.random.default_rng(seed)
    q = TRUE_MEAN + 0.8 * t + 0.02 * rng.normal(size=N)
    return {"q": q, "class": "DRIFT", "true_mean": None, "expect": "Unsettled", "kw": {}}


def fixture_sw(seed: int, base: int) -> dict:
    rng = np.random.default_rng(seed)
    q = np.zeros(N)
    # Intermittent two-level switching on long blocks
    block = N // 8
    level = 1.0
    for i in range(0, N, block):
        q[i : i + block] = level
        level *= -1.0
    q = q + 0.02 * rng.normal(size=N)
    return {"q": q, "class": "SW", "true_mean": None, "expect": "Switching", "kw": {}}


def fixture_noise(seed: int, base: int) -> dict:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N)
    f = np.fft.rfftfreq(N)
    f = np.maximum(f, 1.0 / N)
    y = np.fft.irfft(np.fft.rfft(w) / np.sqrt(f), n=N)
    y = y / (np.std(y) + 1e-30)
    return {"q": y, "class": "NOISE", "true_mean": 0.0, "expect": None, "kw": {}}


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

    # C1: STAT, STAT0 → Settled; DRIFT → Unsettled; SW → Switching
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

    # C2 coverage STAT and STAT0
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

    # C3 false Settled on DRIFT ∪ SW
    false = []
    for cls in ("DRIFT", "SW"):
        for r in per[cls]:
            false.append(r["rep"]["verdict"] == "Settled")
    c3_rate = float(np.mean(false)) if false else 0.0

    # C4 TRAN Settled; TRAN_SHORT Not assessable (or Unsettled acceptable? plan: too-short → NA)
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
        "C4": {
            "pass": bool(c4),
            "TRAN_settled": c4_tran,
            "TRAN_SHORT_na": c4_short,
        },
    }
    ship = all(c["pass"] for c in criteria.values())
    return {"criteria": criteria, "go_no_go": "SHIP" if ship else "DROP", "per_counts": {k: len(v) for k, v in by.items()}}


def main():
    t0 = time.time()
    import subprocess

    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    primary = _aggregate(PRIMARY, 6101)
    confirm = _aggregate(CONFIRM, 6161)
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "primary": primary,
        "confirmation": confirm,
        "go_no_go": "SHIP" if ship else "DROP",
        "elapsed_s": time.time() - t0,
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
    ax.set_title("2.10.0 Item 5 — statistical convergence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "item5_statistical_convergence_gates.png")
    fig.savefig(FIG / "item5_statistical_convergence_gates.pdf")
    plt.close(fig)
    print(
        json.dumps(
            {
                "go_no_go": metrics["go_no_go"],
                "primary": {k: v.get("pass") for k, v in primary["criteria"].items()},
                "confirmation": {k: v.get("pass") for k, v in confirm["criteria"].items()},
                "primary_detail": primary["criteria"],
            },
            indent=2,
        )
    )
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
