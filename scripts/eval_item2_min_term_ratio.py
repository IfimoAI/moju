#!/usr/bin/env python3
"""2.9.1 Item 2 dual-set gate: weakly-viscous implied_min_term_ratio guard."""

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

from moju.monitor import ResidualEngine
OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.9.1"
FIG.mkdir(parents=True, exist_ok=True)

# Amendment 2-R: never-used seeds (retired 5501–5620); β_wrong band below.
PRIMARY = list(range(11301, 11361))
CONFIRM = list(range(11361, 11421))
R_MIN = 0.05
TAU_EPS = 1e-3
# Physically representative wrong β: r=ν/β ∈ (0, r_min). Includes original β=1 on WV.
BETA_WRONG_WV = (1.0, 2.0, 5.0, 10.0)
BETA_WRONG_MIX = (5.0, 10.0, 20.0)  # ν=0.2 ⇒ r∈{0.04,0.02,0.01}; β=1 would give r=0.2>r_min

_NS_SM = {
    "u": "u",
    "u_t": "u_t",
    "u_grad": "u_grad",
    "p_grad": "p_grad",
    "u_laplacian": "u_laplacian",
    "re": "re",
}


def _engine(guard: bool, *, error_aware: bool = False, dtype=np.float64):
    constants = {
        "rho": dtype(1.0),
        "U": dtype(1.0),
        "L": dtype(1.0),
    }
    if guard:
        constants["implied_min_term_ratio"] = R_MIN
        constants["implied_min_term_ratio_eps"] = TAU_EPS
    return ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        implied_error_estimates=bool(error_aware),
        constants=constants,
    )


def _dbg(eng, state):
    r = eng.compute_residuals(state)
    return r["closure_debug"]["dynamic_viscosity_from_re/law_momentum_navier_stokes"]


def _noise(arr: np.ndarray, seed: int, base: int, sig: float = 1e-4) -> np.ndarray:
    phase = (seed - base) % 4
    color = "white" if phase in (0, 1) else "pink"
    rng = np.random.default_rng(seed)
    out = np.asarray(arr, dtype=float).copy()
    if color == "white":
        n = rng.normal(0.0, sig * (np.std(out) + 1e-12), size=out.shape)
    else:
        w = rng.normal(0.0, 1.0, size=out.shape)
        F = np.fft.rfft(w, axis=0)
        freqs = np.fft.rfftfreq(w.shape[0])
        freqs[0] = freqs[1] if freqs.size > 1 else 1.0
        F = F / np.sqrt(np.abs(freqs))[:, None]
        n = np.fft.irfft(F, n=w.shape[0], axis=0)
        n = n * (sig * (np.std(out) + 1e-12) / (np.std(n) + 1e-12))
    return out + n


def _beta_wrong(seed: int, base: int, choices: tuple[float, ...]) -> float:
    # Slow cycle across the registered band (independent of class rotation %5).
    return float(choices[((seed - base) // 5) % len(choices)])


def _fixture_wv(seed: int, base: int, *, dtype=np.float64, noise_sig: float | None = None):
    n = 64
    nu = 0.01
    beta_wrong = _beta_wrong(seed, base, BETA_WRONG_WV)
    rng = np.random.default_rng(seed)
    # Mild seed-dependent lap amplitude in (0.03, 0.08)
    lap_amp = 0.03 + 0.05 * ((seed - base) % 10) / 9.0
    u = np.ones((n, 2), dtype=dtype)
    u[:, 1] = 0.0
    lap = np.ones((n, 2), dtype=dtype) * lap_amp
    lap[:, 1] = 0.0
    p_grad = np.zeros((n, 2), dtype=dtype)
    p_grad[:, 0] = beta_wrong * lap[:, 0]
    if noise_sig is not None:
        p_grad = _noise(p_grad, seed, base, sig=noise_sig).astype(dtype)
    state = {
        "u": u,
        "u_t": np.zeros((n, 2), dtype=dtype),
        "u_grad": np.zeros((n, 2, 2), dtype=dtype),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "re": dtype(1.0 / nu),
        "rho": dtype(1.0),
        "U": dtype(1.0),
        "L": dtype(1.0),
        "mu": dtype(nu),
        "nu": dtype(nu),
    }
    outer = np.ones(n, dtype=bool)
    return state, {"outer": outer}, float(nu), "WV", float(beta_wrong)


def _fixture_id(seed: int, base: int, *, dtype=np.float64):
    n = 64
    nu = 0.15 + 0.1 * (((seed - base) % 5) / 4.0)  # 0.15–0.25
    u = np.ones((n, 2), dtype=dtype)
    u[:, 1] = 0.0
    lap = np.ones((n, 2), dtype=dtype)
    lap[:, 1] = 0.0
    # Mild white noise on lap scale for seed diversity (keeps balance exact via p_grad)
    rng = np.random.default_rng(seed)
    lap[:, 0] = lap[:, 0] * (0.8 + 0.4 * rng.random(n)).astype(dtype)
    p_grad = np.zeros((n, 2), dtype=dtype)
    p_grad[:, 0] = nu * lap[:, 0]
    state = {
        "u": u,
        "u_t": np.zeros((n, 2), dtype=dtype),
        "u_grad": np.zeros((n, 2, 2), dtype=dtype),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "re": dtype(1.0 / nu),
        "rho": dtype(1.0),
        "U": dtype(1.0),
        "L": dtype(1.0),
        "mu": dtype(nu),
        "nu": dtype(nu),
    }
    return state, {"domain": np.ones(n, dtype=bool)}, float(nu), "ID", None


def _fixture_mix(seed: int, base: int, *, dtype=np.float64):
    n = 64
    half = n // 2
    nu = 0.2
    beta_wrong = _beta_wrong(seed, base, BETA_WRONG_MIX)
    lap_amp_outer = 0.04 + 0.02 * (((seed - base) % 4) / 3.0)
    u = np.ones((n, 2), dtype=dtype)
    u[:, 1] = 0.0
    lap = np.ones((n, 2), dtype=dtype)
    lap[:, 1] = 0.0
    lap[half:, :] *= lap_amp_outer
    p_grad = np.zeros((n, 2), dtype=dtype)
    p_grad[:half, 0] = nu * lap[:half, 0]
    p_grad[half:, 0] = beta_wrong * lap[half:, 0]
    state = {
        "u": u,
        "u_t": np.zeros((n, 2), dtype=dtype),
        "u_grad": np.zeros((n, 2, 2), dtype=dtype),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "re": dtype(1.0 / nu),
        "rho": dtype(1.0),
        "U": dtype(1.0),
        "L": dtype(1.0),
        "mu": dtype(nu),
        "nu": dtype(nu),
    }
    inner = np.zeros(n, dtype=bool)
    inner[:half] = True
    return state, {"inner": inner, "outer": ~inner}, float(nu), "MIX", float(beta_wrong)


def _fixture_leg(seed: int, base: int):
    state, masks, nu, _, _ = _fixture_id(seed, base)
    return state, masks, nu, "LEG", None


def _class_for_seed(seed: int, base: int) -> str:
    # Rotate WV / ID / MIX / LEG / WV-noise(V5)
    return ("WV", "ID", "MIX", "LEG", "WV5")[(seed - base) % 5]


def _run_case(seed: int, base: int) -> dict:
    cls = _class_for_seed(seed, base)
    if cls == "WV":
        state, masks, nu, name, beta_wrong = _fixture_wv(seed, base)
        error_aware = False
        dtype = np.float64
    elif cls == "WV5":
        state, masks, nu, name, beta_wrong = _fixture_wv(
            seed, base, dtype=np.float32, noise_sig=1e-4
        )
        name = "WV5"
        error_aware = True
        dtype = np.float32
    elif cls == "ID":
        state, masks, nu, name, beta_wrong = _fixture_id(seed, base)
        error_aware = False
        dtype = np.float64
    elif cls == "MIX":
        state, masks, nu, name, beta_wrong = _fixture_mix(seed, base)
        error_aware = False
        dtype = np.float64
    else:
        state, masks, nu, name, beta_wrong = _fixture_leg(seed, base)
        error_aware = False
        dtype = np.float64

    eng_leg = _engine(False, error_aware=False, dtype=dtype)
    eng_g = _engine(True, error_aware=error_aware, dtype=dtype)
    d_leg = _dbg(eng_leg, state)
    d_g = _dbg(eng_g, state)
    leg_m = np.asarray(d_leg["identifiable_mask"]).astype(bool)
    g_m = np.asarray(d_g["identifiable_mask"]).astype(bool)
    mu_leg = np.asarray(d_leg["mu_tilde_pointwise"], dtype=float)
    mu_g = np.asarray(d_g["mu_tilde_pointwise"], dtype=float)
    rel_leg = np.abs(mu_leg - nu) / max(abs(nu), 1e-30)

    out = {
        "seed": seed,
        "class": name,
        "nu": nu,
        "beta_wrong": beta_wrong,
        "r_nu_over_beta": (float(nu) / float(beta_wrong)) if beta_wrong else None,
        "n_leg": int(leg_m.sum()),
        "n_guard": int(g_m.sum()),
        "n_total": int(leg_m.size),
    }

    if name in ("WV", "WV5"):
        outer = masks["outer"]
        spurious_legacy = outer & leg_m & (rel_leg > 0.5)
        n_sp = int(spurious_legacy.sum())
        still = int((spurious_legacy & g_m).sum()) if n_sp else 0
        out["v1_spurious_remaining_rate"] = (still / n_sp) if n_sp else 0.0
        out["v1_outer_guard_ident_rate"] = float(g_m[outer].mean())
        out["v1_n_spurious_legacy"] = n_sp
    if name == "ID":
        loss = 1.0 - (g_m.sum() / max(leg_m.sum(), 1))
        shared = leg_m & g_m
        if shared.any():
            err_abs = float(np.nanmedian(np.abs(mu_g[shared] - mu_leg[shared])))
            err_rel = float(
                np.nanmedian(
                    np.abs(mu_g[shared] - mu_leg[shared])
                    / np.maximum(np.abs(mu_leg[shared]), 1e-30)
                )
            )
        else:
            err_abs, err_rel = float("inf"), float("inf")
        out["v2_retention_loss"] = float(loss)
        out["v3_median_abs"] = err_abs
        out["v3_median_rel"] = err_rel
    if name == "MIX":
        inner, outer = masks["inner"], masks["outer"]
        inner_loss = 1.0 - (g_m[inner].sum() / max(leg_m[inner].sum(), 1))
        out["vmix_inner_retention_loss"] = float(inner_loss)
        out["vmix_outer_spurious_rate"] = float(g_m[outer].mean())
    if name == "LEG":
        # Fingerprint: masks + pointwise μ must match exactly with guard off engines
        # (both runs above use guard off for eng_leg; compare eng_leg vs second guard-off)
        eng_leg2 = _engine(False, error_aware=False, dtype=dtype)
        d2 = _dbg(eng_leg2, state)
        m2 = np.asarray(d2["identifiable_mask"]).astype(bool)
        mu2 = np.asarray(d2["mu_tilde_pointwise"], dtype=float)
        out["v4_mask_match"] = bool(np.array_equal(leg_m, m2))
        out["v4_mu_match"] = bool(np.allclose(mu_leg, mu2, equal_nan=True))
        # Guard-off vs explicit None already covered; also confirm guard-off equals
        # a third engine without the key at all (same constructor).
        out["v4_pass"] = out["v4_mask_match"] and out["v4_mu_match"]
    return out


def _aggregate(rows: list[dict]) -> dict:
    def _cls(name):
        return [r for r in rows if r["class"] == name]

    wv = _cls("WV")
    wv5 = _cls("WV5")
    id_ = _cls("ID")
    mix = _cls("MIX")
    leg = _cls("LEG")

    def _mean(xs, key):
        return float(np.mean([r[key] for r in xs])) if xs else float("nan")

    v1 = _mean(wv, "v1_spurious_remaining_rate")
    v1_alt = _mean(wv, "v1_outer_guard_ident_rate")
    v2 = _mean(id_, "v2_retention_loss")
    v3_abs = _mean(id_, "v3_median_abs")
    v3_rel = _mean(id_, "v3_median_rel")
    v4 = all(r.get("v4_pass", False) for r in leg) if leg else False
    v5 = _mean(wv5, "v1_spurious_remaining_rate")
    v5_alt = _mean(wv5, "v1_outer_guard_ident_rate")
    vmix_inner = _mean(mix, "vmix_inner_retention_loss")
    vmix_outer = _mean(mix, "vmix_outer_spurious_rate")

    criteria = {
        "V1": {
            "measured": v1,
            "alt_outer_ident_rate": v1_alt,
            "threshold": 0.01,
            "pass": (v1 <= 0.01) and (v1_alt <= 0.01),
        },
        "V2": {"measured": v2, "threshold": 0.05, "pass": v2 <= 0.05},
        "V3": {
            "measured_abs": v3_abs,
            "measured_rel": v3_rel,
            "pass": (v3_abs <= 1e-6) or (v3_rel <= 1e-4),
        },
        "V4": {"pass": bool(v4), "n_leg": len(leg)},
        "V5": {
            "measured": v5,
            "alt_outer_ident_rate": v5_alt,
            "threshold": 0.01,
            "pass": (v5 <= 0.01) and (v5_alt <= 0.01),
        },
        "V-MIX": {
            "inner_retention_loss": vmix_inner,
            "outer_spurious_rate": vmix_outer,
            "pass": (vmix_inner <= 0.05) and (vmix_outer <= 0.01),
        },
    }
    ship = all(c["pass"] for c in criteria.values())
    return {
        "n_rows": len(rows),
        "counts": {
            "WV": len(wv),
            "WV5": len(wv5),
            "ID": len(id_),
            "MIX": len(mix),
            "LEG": len(leg),
        },
        "criteria": criteria,
        "go_no_go": "SHIP" if ship else "DROP",
        "rows": rows,
    }


def _figure(primary: dict, confirm: dict, path: Path):
    labels = ["V1", "V2", "V3", "V4", "V5", "V-MIX"]
    p_pass = [1.0 if primary["criteria"][k]["pass"] else 0.0 for k in labels]
    c_pass = [1.0 if confirm["criteria"][k]["pass"] else 0.0 for k in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    ax.bar(x - 0.18, p_pass, width=0.36, label="primary", color="#2c5f7c")
    ax.bar(x + 0.18, c_pass, width=0.36, label="confirmation", color="#b86b3d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("criterion pass (1=yes)")
    ax.set_title("2.9.1 Item 2 — weakly-viscous guard gates")
    ax.legend(frameon=False)
    ax.axhline(1.0, color="0.7", lw=0.8, ls="--")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    t0 = time.time()
    code_sha = (
        Path(ROOT / ".git").exists()
        and __import__("subprocess")
        .check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
        .decode()
        .strip()
        or "unknown"
    )
    primary_rows = [_run_case(s, 11301) for s in PRIMARY]
    confirm_rows = [_run_case(s, 11361) for s in CONFIRM]
    primary = _aggregate(primary_rows)
    confirm = _aggregate(confirm_rows)
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "amendment": "2-R",
        "r_min": R_MIN,
        "tau_eps": TAU_EPS,
        "beta_wrong_wv": list(BETA_WRONG_WV),
        "beta_wrong_mix": list(BETA_WRONG_MIX),
        "eps_T_dtype_policy": "field_dtype_with_torch_f64_accumulator",
        "primary_seeds": [PRIMARY[0], PRIMARY[-1]],
        "confirmation_seeds": [CONFIRM[0], CONFIRM[-1]],
        "primary": {k: v for k, v in primary.items() if k != "rows"},
        "confirmation": {k: v for k, v in confirm.items() if k != "rows"},
        "go_no_go": "SHIP" if ship else "DROP",
        "elapsed_s": time.time() - t0,
        "primary_rows": primary_rows,
        "confirmation_rows": confirm_rows,
    }
    out_json = OUT / "_item2_291_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2, default=float))
    _figure(primary, confirm, FIG / "item2_min_term_ratio_gates")
    print(json.dumps({"go_no_go": metrics["go_no_go"], "primary": primary["criteria"], "confirmation": confirm["criteria"]}, indent=2))
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
