"""2.9.1 Item 2 — opt-in weakly-viscous min-term-ratio guard."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from moju.monitor import ResidualEngine
from moju.monitor.law_implied_diagnostics import DEFAULT_IMPLIED_TERM_FRACTION

_NS_SM = {
    "u": "u",
    "u_t": "u_t",
    "u_grad": "u_grad",
    "p_grad": "p_grad",
    "u_laplacian": "u_laplacian",
    "re": "re",
}


def _stokes_wv_outer(n: int = 64, nu: float = 0.01, beta_wrong: float = 1.0):
    """Outer half: ∇p = β_wrong ∇²u with β_wrong ≫ ν (legacy FP; guard should clear)."""
    u = jnp.ones((n, 2)).at[:, 1].set(0.0)
    lap = jnp.ones((n, 2)).at[:, 1].set(0.0)
    # Keep a tiny but nonzero lap so projection is defined; inflate p_grad.
    lap = lap * 0.05
    p_grad = jnp.zeros((n, 2)).at[:, 0].set(beta_wrong * lap[:, 0])
    state = {
        "u": u,
        "u_t": jnp.zeros((n, 2)),
        "u_grad": jnp.zeros((n, 2, 2)),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "re": 1.0 / nu,
        "rho": 1.0,
        "U": 1.0,
        "L": 1.0,
        "mu": nu,
        "nu": nu,
    }
    outer = np.ones(n, dtype=bool)
    return state, {"outer": outer}


def _stokes_id(n: int = 64, nu: float = 0.2):
    u = jnp.ones((n, 2)).at[:, 1].set(0.0)
    lap = jnp.ones((n, 2)).at[:, 1].set(0.0)
    p_grad = jnp.zeros((n, 2)).at[:, 0].set(nu * lap[:, 0])
    state = {
        "u": u,
        "u_t": jnp.zeros((n, 2)),
        "u_grad": jnp.zeros((n, 2, 2)),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "re": 1.0 / nu,
        "rho": 1.0,
        "U": 1.0,
        "L": 1.0,
        "mu": nu,
        "nu": nu,
    }
    return state


def _stokes_mix(n: int = 64, nu: float = 0.2, beta_wrong: float = 10.0):
    """Inner exact Stokes; outer inflated-β false positive (β≫ν ⇒ r=ν/β < r_min)."""
    half = n // 2
    u = jnp.ones((n, 2)).at[:, 1].set(0.0)
    lap = jnp.ones((n, 2)).at[:, 1].set(0.0)
    lap = lap.at[half:, :].multiply(0.05)
    p_grad = jnp.zeros((n, 2))
    p_grad = p_grad.at[:half, 0].set(nu * lap[:half, 0])
    p_grad = p_grad.at[half:, 0].set(beta_wrong * lap[half:, 0])
    state = {
        "u": u,
        "u_t": jnp.zeros((n, 2)),
        "u_grad": jnp.zeros((n, 2, 2)),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "re": 1.0 / nu,
        "rho": 1.0,
        "U": 1.0,
        "L": 1.0,
        "mu": nu,
        "nu": nu,
    }
    inner = np.zeros(n, dtype=bool)
    inner[:half] = True
    return state, {"inner": inner, "outer": ~inner}


def _dbg(eng, state):
    r = eng.compute_residuals(state)
    return r["closure_debug"]["dynamic_viscosity_from_re/law_momentum_navier_stokes"]


def test_guard_off_legacy_bit_identical_on_id():
    state = _stokes_id()
    eng_a = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={"rho": 1.0, "U": 1.0, "L": 1.0},
    )
    eng_b = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={
            "rho": 1.0,
            "U": 1.0,
            "L": 1.0,
            "implied_min_term_ratio": None,
        },
    )
    da, db = _dbg(eng_a, state), _dbg(eng_b, state)
    assert bool(da["identifiable"]) and bool(db["identifiable"])
    assert np.allclose(np.asarray(da["identifiable_mask"]), np.asarray(db["identifiable_mask"]))
    assert np.allclose(
        np.asarray(da["mu_tilde_pointwise"]),
        np.asarray(db["mu_tilde_pointwise"]),
        equal_nan=True,
    )


def test_wv_legacy_identifies_but_guard_clears():
    state, masks = _stokes_wv_outer()
    eng_leg = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={"rho": 1.0, "U": 1.0, "L": 1.0},
    )
    eng_g = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={
            "rho": 1.0,
            "U": 1.0,
            "L": 1.0,
            "implied_min_term_ratio": 0.05,
            "implied_min_term_ratio_eps": 1e-3,
        },
    )
    d_leg, d_g = _dbg(eng_leg, state), _dbg(eng_g, state)
    leg_m = np.asarray(d_leg["identifiable_mask"])
    g_m = np.asarray(d_g["identifiable_mask"])
    assert float(np.mean(leg_m[masks["outer"]])) > 0.9
    assert float(np.mean(g_m[masks["outer"]])) <= 0.01
    assert d_g.get("min_term_ratio_guard") is True


def test_id_retention_under_guard():
    state = _stokes_id()
    eng_leg = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={"rho": 1.0, "U": 1.0, "L": 1.0},
    )
    eng_g = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={
            "rho": 1.0,
            "U": 1.0,
            "L": 1.0,
            "implied_min_term_ratio": 0.05,
        },
    )
    d_leg, d_g = _dbg(eng_leg, state), _dbg(eng_g, state)
    leg_n = int(np.sum(np.asarray(d_leg["identifiable_mask"])))
    g_n = int(np.sum(np.asarray(d_g["identifiable_mask"])))
    loss = 1.0 - (g_n / max(leg_n, 1))
    assert loss <= 0.05
    shared = np.asarray(d_leg["identifiable_mask"]) & np.asarray(d_g["identifiable_mask"])
    mu_leg = np.asarray(d_leg["mu_tilde_pointwise"])
    mu_g = np.asarray(d_g["mu_tilde_pointwise"])
    assert np.allclose(mu_leg[shared], mu_g[shared], rtol=1e-4, atol=1e-6)


def test_mix_inner_keep_outer_clear():
    state, masks = _stokes_mix()
    eng_leg = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={"rho": 1.0, "U": 1.0, "L": 1.0},
    )
    eng_g = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={
            "rho": 1.0,
            "U": 1.0,
            "L": 1.0,
            "implied_min_term_ratio": 0.05,
        },
    )
    d_leg, d_g = _dbg(eng_leg, state), _dbg(eng_g, state)
    leg_m = np.asarray(d_leg["identifiable_mask"])
    g_m = np.asarray(d_g["identifiable_mask"])
    inner_loss = 1.0 - (
        float(np.sum(g_m[masks["inner"]])) / max(float(np.sum(leg_m[masks["inner"]])), 1.0)
    )
    outer_spurious = float(np.mean(g_m[masks["outer"]]))
    assert inner_loss <= 0.05
    assert outer_spurious <= 0.01
    assert DEFAULT_IMPLIED_TERM_FRACTION == 0.1
