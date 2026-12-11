#!/usr/bin/env python3
"""2.9.1 Item 1 dual-set gate: batched vs loop side-spec parity."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Prefer this worktree over any editable install of another checkout.
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import (
    BodySurface,
    BoundarySpec,
    ConservationSpec,
    ForceFieldSpec,
    FrameAccelerationSpec,
    InitialConditionSpec,
    ResidualEngine,
    evaluate,
)

OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.9.1"
FIG.mkdir(parents=True, exist_ok=True)

# Amendment 1-R: never-used seeds (retired 5101–5160).
PRIMARY = list(range(11201, 11231))
CONFIRM = list(range(11231, 11261))
TOL = 1e-10


def _noise(arr: np.ndarray, seed: int, base: int) -> np.ndarray:
    phase = (seed - base) % 4
    color = "white" if phase in (0, 1) else "pink"
    sig = 1e-4 if phase in (0, 2) else 1e-3
    rng = np.random.default_rng(seed)
    out = np.asarray(arr, dtype=float).copy()
    if color == "white":
        n = rng.normal(0.0, sig * (np.std(out) + 1e-12), size=out.shape)
    else:
        w = rng.normal(0.0, 1.0, size=out.shape)
        # simple 1/f-ish along last axis
        F = np.fft.rfft(w, axis=-1)
        freqs = np.fft.rfftfreq(w.shape[-1])
        freqs[0] = freqs[1] if freqs.size > 1 else 1.0
        F = F / np.sqrt(np.abs(freqs))
        n = np.fft.irfft(F, n=w.shape[-1], axis=-1)
        n = n * (sig * (np.std(out) + 1e-12) / (np.std(n) + 1e-12))
    return out + n


def _compare(a: dict, b: dict) -> dict:
    cats_a = a.get("per_category") or {}
    cats_b = b.get("per_category") or {}
    keys = sorted(set(cats_a) | set(cats_b))
    max_abs = 0.0
    for k in keys:
        max_abs = max(max_abs, abs(float(cats_a.get(k, 0.0)) - float(cats_b.get(k, 0.0))))
    max_abs = max(
        max_abs,
        abs(float(a.get("overall_admissibility_score", 0.0)) - float(b.get("overall_admissibility_score", 0.0))),
    )
    return {
        "max_abs_category_delta": max_abs,
        "pass": max_abs <= TOL,
        "execution_batched": a.get("execution"),
        "execution_loop": b.get("execution"),
    }


def class_bc(seed: int, base: int) -> dict:
    x = np.linspace(0.0, 1.0, 16)
    u = np.sin(np.pi * x)[None, :].copy()
    u[..., 0] = 0.0
    u = _noise(u, seed, base)
    u[..., 0] = 0.0
    state = {"x": x, "t": np.array([0.0]), "hx": float(x[1] - x[0]), "ht": 1.0, "u": u}
    eng = ResidualEngine(
        laws=[],
        boundary_specs=[BoundarySpec(kind="dirichlet", segment="left", value=0.0, state_key="u")],
        constants={"hx": float(x[1] - x[0]), "ht": 1.0},
    )
    return {"engine": eng, "candidates": [state, dict(state)], "class": "BC-D"}


def class_ic(seed: int, base: int) -> dict:
    x = np.linspace(0.0, 1.0, 16)
    t = np.linspace(0.0, 1.0, 8)
    T, X = np.meshgrid(t, x, indexing="ij")
    u = np.sin(np.pi * X) * np.exp(-0.01 * np.pi**2 * T)
    u = _noise(u, seed, base)
    u[0, :] = np.sin(np.pi * x)  # exact IC
    state = {"x": x, "t": t, "hx": float(x[1] - x[0]), "ht": float(t[1] - t[0]), "u": u}
    eng = ResidualEngine(
        laws=[],
        initial_condition_specs=[
            InitialConditionSpec(state_key="u", value=np.sin(np.pi * x), t0=0.0)
        ],
        constants={"hx": float(x[1] - x[0]), "ht": float(t[1] - t[0])},
    )
    return {"engine": eng, "candidates": [state, dict(state)], "class": "IC"}


def class_cons(seed: int, base: int) -> dict:
    x = np.linspace(0.0, 1.0, 16)
    t = np.linspace(0.0, 1.0, 8)
    hx, ht = float(x[1] - x[0]), float(t[1] - t[0])
    mass = np.ones((len(t), len(x)))
    mass = _noise(mass, seed, base)
    state = {
        "x": x,
        "t": t,
        "hx": hx,
        "ht": ht,
        "rho": mass.copy(),
        "mass": mass,
        "mass_source": np.zeros_like(mass),
    }
    eng = ResidualEngine(
        laws=[],
        conservation_specs=[ConservationSpec("mass", "global")],
        constants={"hx": hx, "ht": ht},
    )
    return {"engine": eng, "candidates": [state, dict(state)], "class": "CONS"}


def class_frame(seed: int, base: int) -> dict:
    x = np.linspace(0.0, 1.0, 16)
    t = np.linspace(0.0, 1.0, 8)
    hx, ht = float(x[1] - x[0]), float(t[1] - t[0])
    a_t = 0.01 * np.sin(2 * np.pi * t)
    a2 = np.broadcast_to(a_t[:, None], (len(t), len(x))).copy()
    u1 = np.cumsum(-a_t) * ht
    u1 = u1 - u1.mean()
    state = {
        "x": x,
        "t": t,
        "hx": hx,
        "ht": ht,
        "rho": np.ones((len(t), len(x))),
        "u": np.broadcast_to(u1[:, None], (len(t), len(x))).copy(),
        "u_t": np.broadcast_to((-a_t)[:, None], (len(t), len(x))).copy(),
        "momentum": np.broadcast_to(u1[:, None], (len(t), len(x))).copy(),
        "momentum_flux": np.zeros((len(t), len(x))),
        "a_frame": a2,
    }
    state["u"] = _noise(state["u"], seed, base)
    fa = FrameAccelerationSpec(a_frame=a2, apply_to_conservation=True, apply_to_laws=True)
    eng = ResidualEngine(
        laws=[],
        conservation_specs=[ConservationSpec("momentum", "global")],
        frame_acceleration=fa,
        constants={"hx": hx, "ht": ht},
    )
    return {"engine": eng, "candidates": [state, dict(state)], "class": "FRAME"}


def class_ff(seed: int, base: int, twobody: bool = False) -> dict:
    N, Ldom, R, rho_f, a = 32, 2.0, 0.5, 1.0, 0.1
    xx = np.linspace(-Ldom, Ldom, N)
    yy = np.linspace(-Ldom, Ldom, N)
    hx = float(xx[1] - xx[0])
    X, Y = np.meshgrid(xx, yy, indexing="xy")
    if not twobody:
        r = np.sqrt(X**2 + Y**2)
        p = np.where(r < R, np.nan, rho_f * (R**2) * a * X / np.maximum(r**2, 1e-30))
        p = np.where(np.isnan(p), np.nan, _noise(np.nan_to_num(p, nan=0.0), seed, base))
        p = np.where(r < R, np.nan, p)
        F_ref = np.array([-rho_f * np.pi * R**2 * a, 0.0])
        bodies = [BodySurface("cyl", (0.0, 0.0), R)]
        name = "FF1"
    else:
        D_main = 1.0
        d = 0.25 * D_main
        Ggap = 0.25 * D_main
        sep = 0.5 * (D_main + d) + Ggap
        c0 = (-0.5 * sep, 0.0)
        c1 = (0.5 * sep, 0.0)
        R0, R1 = 0.5 * D_main, 0.5 * d
        G = np.array([0.15, -0.08])
        f = np.array([0.04, 0.02])
        p = G[0] * X + G[1] * Y
        txx, tyy, txy = f[0] * X, f[1] * Y, np.zeros_like(X)
        r0 = np.sqrt((X - c0[0]) ** 2 + (Y - c0[1]) ** 2)
        r1 = np.sqrt((X - c1[0]) ** 2 + (Y - c1[1]) ** 2)
        interior = (r0 < R0) | (r1 < R1)
        p = np.where(interior, np.nan, p)
        txx = np.where(interior, np.nan, txx)
        tyy = np.where(interior, np.nan, tyy)
        txy = np.where(interior, np.nan, txy)
        # Stacked τ is batchable (nested dicts are not).
        tau = np.stack([txx, tyy, txy], axis=-1)
        F_ref = (-np.pi * R0**2 * G + np.pi * R0**2 * f) + (-np.pi * R1**2 * G + np.pi * R1**2 * f)
        bodies = [BodySurface("main", c0, R0), BodySurface("piggy", c1, R1)]
        name = "FF2"
        st = {"x": xx, "y": yy, "hx": hx, "hy": hx, "p": p, "tau": tau}
        eng = ResidualEngine(
            laws=[],
            force_field_specs=[
                ForceFieldSpec(bodies=bodies, force_ref=F_ref, force_scale=0.5 * 1.0 * 1.0**2 * D_main, name="twobody")
            ],
        )
        return {"engine": eng, "candidates": [st, dict(st)], "class": name}
    F_scale = 0.5 * rho_f * 1.0**2 * (2 * R)
    eng = ResidualEngine(
        laws=[],
        force_field_specs=[ForceFieldSpec(bodies=bodies, force_ref=F_ref, force_scale=F_scale)],
    )
    st = {"x": xx, "y": yy, "hx": hx, "hy": hx, "p": p}
    return {"engine": eng, "candidates": [st, dict(st)], "class": name}


def class_none() -> dict:
    L, rho, cp, k = 0.02, 2700.0, 900.0, 200.0
    alpha = k / (rho * cp)
    x = np.linspace(0.0, L, 16)
    T_lap = np.ones_like(x) * (40.0 / L**2)
    state = {
        "x": x,
        "T": 300.0 + 20.0 * (1.0 - x / L) ** 2,
        "T_t": alpha * T_lap,
        "T_laplacian": T_lap,
        "L": np.ones_like(x) * L,
        "k": np.ones_like(x) * k,
        "rho": np.ones_like(x) * rho,
        "cp": np.ones_like(x) * cp,
        "alpha": np.ones_like(x) * alpha,
    }
    eng = ResidualEngine(
        laws=[{"name": "fourier_conduction"}],
        constants={"alpha": float(alpha), "fo": float(alpha), "L": 1.0, "t": 1.0},
    )
    return {"engine": eng, "candidates": [state, dict(state)], "class": "NONE"}


def run_one(fx: dict) -> dict:
    eng, cands = fx["engine"], fx["candidates"]
    b = evaluate(eng, cands, weighted_norms=False)[0]
    l = evaluate(eng, cands, weighted_norms=False, evaluate_debug_loop=True)[0]
    cmp_ = _compare(b, l)
    side_ok = True
    cls = fx["class"]
    if cls.startswith("BC"):
        side_ok = any(str(k).startswith("boundary_conditions/") for k in b["per_key"])
    elif cls == "IC":
        side_ok = any(str(k).startswith("initial_conditions/") for k in b["per_key"])
    elif cls == "CONS":
        side_ok = bool(b.get("conservation_budgets"))
    elif cls == "FRAME":
        side_ok = bool(b.get("conservation_budgets")) or any(
            "frame" in str(k) for k in b["per_key"]
        )
    elif cls.startswith("FF"):
        side_ok = bool(b.get("force_field_reports"))
    return {
        "class": cls,
        **cmp_,
        "side_present": side_ok,
        "pass": bool(cmp_["pass"] and side_ok and b.get("execution") == "batched"),
    }


def run_set(name: str, seeds: list[int], base: int) -> dict:
    rows = []
    makers = [
        lambda s: class_bc(s, base),
        lambda s: class_ic(s, base),
        lambda s: class_cons(s, base),
        lambda s: class_frame(s, base),
        lambda s: class_ff(s, base, False),
        lambda s: class_ff(s, base, True),
    ]
    # Use first 5 seeds cycling classes + NONE once
    for i, seed in enumerate(seeds[:30]):
        fx = makers[i % len(makers)](seed)
        rows.append({"seed": seed, **run_one(fx)})
    rows.append({"seed": None, **run_one(class_none())})
    n_pass = sum(1 for r in rows if r["pass"])
    return {
        "set": name,
        "n": len(rows),
        "n_pass": n_pass,
        "pass": n_pass == len(rows),
        "max_delta": max(r["max_abs_category_delta"] for r in rows),
        "rows": rows,
    }


def main() -> None:
    t0 = time.time()
    import subprocess

    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    primary = run_set("primary", PRIMARY, 11201)
    confirm = run_set("confirmation", CONFIRM, 11231)
    hold = bool(primary["pass"] and confirm["pass"])
    metrics = {
        "item": 1,
        "amendment": "1-R",
        "code_sha": code_sha,
        "go_no_go": "SHIP" if hold else "DROP",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary": primary,
        "confirmation": confirm,
        "tol": TOL,
        "seeds": {"primary": PRIMARY, "confirmation": CONFIRM},
        "tau_form_ff2": "stacked",
    }
    (OUT / "_item1_291_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    # Figure: max category delta by class
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for label, block, color in (
        ("primary", primary, "#0072B2"),
        ("confirmation", confirm, "#D55E00"),
    ):
        by = {}
        for r in block["rows"]:
            by.setdefault(r["class"], []).append(r["max_abs_category_delta"])
        xs = list(by)
        ys = [max(by[k]) for k in xs]
        ax.plot(xs, ys, "o-", label=label, color=color)
    ax.axhline(TOL, color="0.4", ls="--", lw=1, label=f"tol={TOL:g}")
    ax.set_ylabel("max |Δ| category score")
    ax.set_title("2.9.1 Item 1 — batched vs loop category parity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "item1_batched_parity.png", dpi=160)
    fig.savefig(FIG / "item1_batched_parity.pdf")
    plt.close(fig)
    print(json.dumps({"go_no_go": metrics["go_no_go"], "primary_pass": primary["pass"], "confirmation_pass": confirm["pass"], "max_delta": max(primary["max_delta"], confirm["max_delta"])}, indent=2))


if __name__ == "__main__":
    main()
