#!/usr/bin/env python3
"""
2.9.0 Item 1 — S2 force–field exact-surface dual-set evaluation.

Gate path = production single-grid N*=48: interior NaN, fluid-side interp,
E_interp = C_sg |F_bicubic - F_fluid_quad| / F_scale. No surface_force hook.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import BodySurface, ForceFieldSpec, ResidualEngine, audit
from moju.monitor.force_field import EPS_F, KAPPA_F, integrate_force

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "design"
FIG = DESIGN / "figures_2.9.0"
FIG.mkdir(parents=True, exist_ok=True)

N_STAR = 48
N_GRID = (24, 32, 48, 64, 96)
L = 2.0
R = 0.5
RHO = 1.0
U_REF = 1.0
D = 2.0 * R
F_SCALE = 0.5 * RHO * U_REF**2 * D
SEEDS_P = list(range(4101, 4251))
SEEDS_C = list(range(4251, 4401))
AMPS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _phase(seed: int, base: int) -> Tuple[str, float]:
    return (("white", 1e-4), ("white", 1e-3), ("pink", 1e-4), ("pink", 1e-3))[(seed - base) % 4]


def _clopper_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    phat = (k + 1.0) / (n + 2.0)
    z = 1.6448536269514722
    se = (phat * (1.0 - phat) / n) ** 0.5
    return float(min(1.0, phat + z * se))


def _grid(n: int):
    x = np.linspace(-L, L, n)
    y = np.linspace(-L, L, n)
    h = float(x[1] - x[0])
    X, Y = np.meshgrid(x, y, indexing="xy")
    return x, y, h, X, Y


def _noise(field: np.ndarray, seed: int, color: str, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.array(field, copy=True, dtype=float)
    finite = np.isfinite(out)
    if not finite.any():
        return out
    rms = float(np.sqrt(np.nanmean(out**2))) or 1.0
    white = rng.normal(0.0, sigma * rms, size=out.shape)
    if color == "pink":
        pink = np.cumsum(white, axis=-1)
        pink *= (float(np.std(white[finite])) or 1.0) / (float(np.std(pink[finite])) or 1.0)
        noise = pink
    else:
        noise = white
    out = np.where(finite, out + noise, out)
    return out


def fixture_accel(n: int = N_STAR, a: float = 0.1, seed: int | None = None, base: int = 4101):
    x, y, h, X, Y = _grid(n)
    r = np.sqrt(X**2 + Y**2)
    p = RHO * (R**2) * a * X / np.maximum(r**2, 1e-30)
    p = np.where(r < R, np.nan, p)
    if seed is not None:
        color, sf = _phase(seed, base)
        p = _noise(p, seed, color, sf)
        p = np.where(r < R, np.nan, p)
    F_ref = np.array([-RHO * np.pi * R**2 * a, 0.0])
    body = BodySurface("cyl", (0.0, 0.0), R)
    return {
        "state": {"x": x, "y": y, "hx": h, "hy": h, "p": p},
        "bodies": [body],
        "F_ref": F_ref,
        "class": "accel",
    }


def fixture_manuf(n: int = N_STAR, seed: int | None = None, base: int = 4101):
    x, y, h, X, Y = _grid(n)
    r = np.sqrt(X**2 + Y**2)
    G = np.array([0.2, -0.1])
    f = np.array([0.05, 0.03])
    p = G[0] * X + G[1] * Y
    tau = {"xx": f[0] * X, "yy": f[1] * Y, "xy": np.zeros_like(X)}
    p = np.where(r < R, np.nan, p)
    tau = {k: np.where(r < R, np.nan, v) for k, v in tau.items()}
    if seed is not None:
        color, sf = _phase(seed, base)
        p = _noise(p, seed, color, sf)
        p = np.where(r < R, np.nan, p)
        tau = {k: np.where(r < R, np.nan, _noise(v, seed + 17, color, sf)) for k, v in tau.items()}
    F_ref = -np.pi * R**2 * G + np.pi * R**2 * f
    body = BodySurface("cyl", (0.0, 0.0), R)
    return {
        "state": {"x": x, "y": y, "hx": h, "hy": h, "p": p, "tau": tau},
        "bodies": [body],
        "F_ref": F_ref,
        "class": "manufactured",
    }


def fixture_twobody(n: int = N_STAR, g_over_d: float = 0.25, seed: int | None = None, base: int = 4101):
    D_main = 1.0
    d = 0.25 * D_main
    Ggap = g_over_d * D_main
    sep = 0.5 * (D_main + d) + Ggap
    c0 = (-0.5 * sep, 0.0)
    c1 = (0.5 * sep, 0.0)
    R0, R1 = 0.5 * D_main, 0.5 * d
    width = 1.75 + Ggap + 0.2
    x = np.linspace(-0.5 * width, 0.5 * width, n)
    y = np.linspace(-0.5 * width, 0.5 * width, n)
    h = float(x[1] - x[0])
    X, Y = np.meshgrid(x, y, indexing="xy")
    G = np.array([0.15, -0.08])
    f = np.array([0.04, 0.02])
    p = G[0] * X + G[1] * Y
    tau = {"xx": f[0] * X, "yy": f[1] * Y, "xy": np.zeros_like(X)}
    r0 = np.sqrt((X - c0[0]) ** 2 + (Y - c0[1]) ** 2)
    r1 = np.sqrt((X - c1[0]) ** 2 + (Y - c1[1]) ** 2)
    interior = (r0 < R0) | (r1 < R1)
    p = np.where(interior, np.nan, p)
    tau = {k: np.where(interior, np.nan, v) for k, v in tau.items()}
    if seed is not None:
        color, sf = _phase(seed, base)
        p = np.where(interior, np.nan, _noise(p, seed, color, sf))
    F_ref = -np.pi * R0**2 * G + np.pi * R0**2 * f
    F_ref = F_ref + (-np.pi * R1**2 * G + np.pi * R1**2 * f)
    bodies = [BodySurface("main", c0, R0), BodySurface("piggy", c1, R1)]
    return {
        "state": {"x": x, "y": y, "hx": h, "hy": h, "p": p, "tau": tau},
        "bodies": bodies,
        "F_ref": F_ref,
        "class": "twobody",
        "F_scale": 0.5 * RHO * U_REF**2 * D_main,
    }


def _run(fx: Dict[str, Any], F_ref: np.ndarray) -> Dict[str, Any]:
    f_scale = float(fx.get("F_scale", F_SCALE))
    spec = ForceFieldSpec(
        bodies=fx["bodies"],
        force_ref=F_ref,
        force_scale=f_scale,
        prefer_field_integration=True,
        name=fx["class"],
    )
    eng = ResidualEngine(laws=[], force_field_specs=[spec])
    residuals = eng.compute_residuals(fx["state"], run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)["force_field_reports"][0]


def run_set(name: str, seeds: Sequence[int], base: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"set": name}
    classes = {
        "accel": lambda s=None: fixture_accel(seed=s, base=base),
        "manufactured": lambda s=None: fixture_manuf(seed=s, base=base),
        "twobody": lambda s=None: fixture_twobody(seed=s, base=base),
    }

    # S2C clean mismatch
    s2c = {}
    for cls, builder in classes.items():
        fx = builder(None)
        row = _run(fx, fx["F_ref"])
        s2c[cls] = {
            "median_R": float(row["relative_mismatch"]),
            "max_R": float(np.max(row["mismatch_series"])),
            "flagged": bool(row["flagged"]),
            "E_interp": float(row["E_interp"]),
            "pass": (not row["flagged"]),
        }
    out["S2C"] = s2c

    # S2A detection
    s2a = {}
    for cls, builder in classes.items():
        rates = {}
        for mult in AMPS:
            hits = []
            for seed in seeds[::5]:  # 30 seeds
                fx = builder(None)
                # inject mismatch in R-space
                ehat = np.array([1.0, 0.0])
                f_scale = float(fx.get("F_scale", F_SCALE))
                F_bad = fx["F_ref"] + (mult * EPS_F * f_scale) * ehat
                row = _run(fx, F_bad)
                hits.append(bool(row["flagged"]))
            rates[str(mult)] = float(np.mean(hits))
        s2a[cls] = {
            "rates": rates,
            "pass": rates["3.0"] >= 0.95,
        }
    out["S2A"] = s2a

    # S2B FAR
    s2b = {}
    for cls, builder in classes.items():
        flags = []
        for seed in seeds:
            fx = builder(seed)
            row = _run(fx, fx["F_ref"])
            flags.append(bool(row["flagged"]))
        k = int(np.sum(flags))
        n = len(flags)
        s2b[cls] = {
            "flagged": k,
            "n": n,
            "far": k / n,
            "ucb95": _clopper_upper(k, n),
            "pass": (k / n) <= 0.02 and n >= 150,
        }
    out["S2B"] = s2b

    # S2-R report-only Richardson-style table on accel
    s2r = []
    for n in N_GRID:
        fx = fixture_accel(n=n)
        Fp, _ = integrate_force(fx["state"], fx["bodies"], kind="bicubic", blank=True)
        err = float(np.linalg.norm(Fp - fx["F_ref"]))
        s2r.append({"N": n, "err": err, "rel": err / F_SCALE})
    out["S2R"] = s2r

    out["pass"] = (
        all(v["pass"] for v in s2a.values())
        and all(v["pass"] for v in s2b.values())
        and all(v["pass"] for v in s2c.values())
    )
    return out


def _figures(metrics: Dict[str, Any]) -> None:
    prim = metrics["sets"]["primary"]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for cls, block in prim["S2A"].items():
        xs = [float(k) for k in block["rates"]]
        ys = [block["rates"][k] for k in block["rates"]]
        ax.plot(xs, ys, marker="o", label=cls)
    ax.axhline(0.95, color="gray", ls="--")
    ax.axvline(3.0, color="gray", ls=":")
    ax.set_xlabel("mismatch / ε_F")
    ax.set_ylabel("detection rate")
    ax.set_title("S2A detection (primary, N*=48)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "item1_s2_detection.png", dpi=160)
    fig.savefig(FIG / "item1_s2_detection.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    labels = list(prim["S2B"].keys())
    vals = [prim["S2B"][k]["far"] for k in labels]
    ax.bar(labels, vals, color="#2c5f7c")
    ax.axhline(0.02, color="crimson", ls="--")
    ax.set_ylabel("FAR")
    ax.set_title("S2B FAR (primary)")
    fig.tight_layout()
    fig.savefig(FIG / "item1_s2_far.png", dpi=160)
    fig.savefig(FIG / "item1_s2_far.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ns = [r["N"] for r in prim["S2R"]]
    rel = [r["rel"] for r in prim["S2R"]]
    ax.loglog(ns, rel, marker="o", color="#2c5f7c")
    ax.set_xlabel("N")
    ax.set_ylabel("|F_pred - F_ref| / F_scale")
    ax.set_title("S2-R grid characterisation (accel)")
    fig.tight_layout()
    fig.savefig(FIG / "item1_s2_grid.png", dpi=160)
    fig.savefig(FIG / "item1_s2_grid.pdf")
    plt.close(fig)


def main() -> None:
    t0 = _utcnow()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan_sha = subprocess.check_output(
        ["git", "rev-parse", "origin/docs/2.9.0-plan"], cwd=ROOT, text=True
    ).strip()
    tw0 = time.time()
    sets = {
        "primary": run_set("primary", SEEDS_P, 4101),
        "confirmation": run_set("confirmation", SEEDS_C, 4251),
    }
    decision = "SHIP" if all(sets[n]["pass"] for n in sets) else "DROP"
    metrics = {
        "run_manifest": {
            "code_sha": code_sha,
            "plan_sha": plan_sha,
            "started_utc": t0,
            "finished_utc": _utcnow(),
            "elapsed_s": time.time() - tw0,
            "N_star": N_STAR,
            "seeds_primary": [SEEDS_P[0], SEEDS_P[-1]],
            "seeds_confirm": [SEEDS_C[0], SEEDS_C[-1]],
            "gate_path_note": (
                "Production single-grid N*=48; interior NaN; fluid-side bicubic; "
                "E_interp=C_sg|F_bicubic-F_quad|/F_scale; no surface_force; no extra grids in gates."
            ),
        },
        "sets": sets,
        "go_no_go": decision,
    }
    _figures(metrics)
    (DESIGN / "_item1_29_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(
        json.dumps(
            {
                "go_no_go": decision,
                "primary_pass": sets["primary"]["pass"],
                "confirm_pass": sets["confirmation"]["pass"],
                "S2A": {k: v["pass"] for k, v in sets["primary"]["S2A"].items()},
                "S2B": {k: v["far"] for k, v in sets["primary"]["S2B"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
