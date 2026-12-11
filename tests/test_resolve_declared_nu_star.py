"""Declared ν★ precedence: ν → μ/(ρUL) if ρUL≠0 → 1/Re if Re≠0 → 1.0."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor import ResidualEngine, evaluate
from moju.monitor.law_implied_diagnostics import _resolve_declared_nu_star

_EMPTY_SM: dict = {}


def _resolve(state, *, rho=None, U=None, L=None):
    return _resolve_declared_nu_star(state, {}, _EMPTY_SM, rho=rho, U=U, L=L)


def test_dtype_eager_is_python_float_binary64():
    """Former host ``float(...)`` is IEEE binary64; eager return matches that."""
    out = _resolve({"nu": 0.01})
    assert type(out) is float
    assert out == pytest.approx(0.01)
    # Python float is always binary64 regardless of jax_enable_x64.
    assert np.asarray(out).dtype == np.float64


def test_nu_given_eager():
    out = _resolve({"nu": 0.03, "mu": 9.0, "rho": 0.0, "U": 1.0, "L": 1.0, "re": 50.0})
    assert out == pytest.approx(0.03)


def test_pointwise_nu_array_kept():
    """Burgers-style (N,) declared fields must not force reshape(())."""
    nu = jnp.full((4,), 0.01)
    out = _resolve({"nu": nu, "re": jnp.full((4,), 100.0)})
    assert jnp.asarray(out).shape == (4,)
    assert jnp.allclose(out, 0.01)


def test_mu_over_rho_ul_valid_eager():
    out = _resolve({"mu": 0.2, "rho": 2.0, "U": 0.5, "L": 4.0, "re": 999.0})
    # 0.2 / (2*0.5*4) = 0.05; Re must not win when den≠0
    assert out == pytest.approx(0.05)


def test_rho_ul_zero_with_re_eager():
    out = _resolve({"mu": 0.2, "rho": 0.0, "U": 1.0, "L": 1.0, "re": 25.0})
    assert out == pytest.approx(1.0 / 25.0)


def test_rho_ul_zero_without_re_eager():
    out = _resolve({"mu": 0.2, "rho": 0.0, "U": 1.0, "L": 1.0})
    assert out == pytest.approx(1.0)


def test_re_zero_eager():
    out = _resolve({"mu": 0.2, "rho": 0.0, "U": 1.0, "L": 1.0, "re": 0.0})
    assert out == pytest.approx(1.0)


def test_re_only_nonzero_eager():
    out = _resolve({"re": 40.0})
    assert out == pytest.approx(0.025)


def test_re_only_zero_eager():
    out = _resolve({"re": 0.0})
    assert out == pytest.approx(1.0)


@jax.jit
def _jit_mu_path(mu, rho, U, L, re):
    """Traced magnitudes; presence of all four + re is fixed at trace time."""
    state = {"mu": mu, "rho": rho, "U": U, "L": L, "re": re}
    return _resolve_declared_nu_star(state, {}, _EMPTY_SM, rho=rho, U=U, L=L)


def test_nu_given_jit():
    @jax.jit
    def f(nu):
        return _resolve_declared_nu_star({"nu": nu}, {}, _EMPTY_SM)

    out = f(jnp.asarray(0.07))
    assert float(out) == pytest.approx(0.07)


def test_mu_over_rho_ul_valid_jit():
    out = _jit_mu_path(
        jnp.asarray(0.2),
        jnp.asarray(2.0),
        jnp.asarray(0.5),
        jnp.asarray(4.0),
        jnp.asarray(999.0),
    )
    assert float(out) == pytest.approx(0.05)


def test_rho_ul_zero_with_re_jit():
    out = _jit_mu_path(
        jnp.asarray(0.2),
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        jnp.asarray(1.0),
        jnp.asarray(25.0),
    )
    assert float(out) == pytest.approx(0.04)


def test_rho_ul_zero_without_re_jit():
    @jax.jit
    def f(mu, rho, U, L):
        state = {"mu": mu, "rho": rho, "U": U, "L": L}
        return _resolve_declared_nu_star(state, {}, _EMPTY_SM, rho=rho, U=U, L=L)

    out = f(jnp.asarray(0.2), jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1.0))
    assert float(out) == pytest.approx(1.0)


def test_re_zero_jit():
    out = _jit_mu_path(
        jnp.asarray(0.2),
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        jnp.asarray(1.0),
        jnp.asarray(0.0),
    )
    assert float(out) == pytest.approx(1.0)


def test_traced_array_dtype_follows_jax_x64_config():
    """Jit path dtype follows jax_enable_x64; eager path is always Python float64."""
    out = _jit_mu_path(
        jnp.asarray(0.2),
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        jnp.asarray(1.0),
        jnp.asarray(25.0),
    )
    expected = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    assert out.dtype == expected


_NS_SM = {
    "u": "u",
    "u_t": "u_t",
    "u_grad": "u_grad",
    "p_grad": "p_grad",
    "u_laplacian": "u_laplacian",
    "re": "re",
}


def _ns_state(n: int, *, beta: float, rho: float, U: float, L: float, re: float, mu: float):
    """Minimal NS state; omit kinematic ``nu`` so μ/(ρUL) or Re path is used."""
    u = jnp.ones((n, 2)).at[:, 1].set(0.0)
    lap = jnp.ones((n, 2)).at[:, 1].set(0.0)
    p_grad = jnp.zeros((n, 2)).at[:, 0].set(beta * lap[:, 0])
    return {
        "u": u,
        "u_t": jnp.zeros((n, 2)),
        "u_grad": jnp.zeros((n, 2, 2)),
        "p_grad": p_grad,
        "u_laplacian": lap,
        "rho": rho,
        "U": U,
        "L": L,
        "mu": mu,
        "re": re,
    }


def test_batched_evaluate_rho_ul_zero_uses_re():
    """Batched evaluate + guard-on must use 1/Re when ρUL=0 (not short-circuit 1.0)."""
    st = _ns_state(32, beta=0.04, rho=0.0, U=1.0, L=1.0, re=25.0, mu=0.2)
    assert _resolve(st, rho=0.0, U=1.0, L=1.0) == pytest.approx(0.04)
    eng = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={
            "rho": 0.0,
            "U": 1.0,
            "L": 1.0,
            "implied_min_term_ratio": 0.05,
            "implied_min_term_ratio_eps": 1e-3,
        },
    )
    reps = evaluate(eng, [st, st], weighted_norms=False)
    assert reps[0]["execution"] == "batched"
    dbg = eng.compute_residuals(st)["closure_debug"][
        "dynamic_viscosity_from_re/law_momentum_navier_stokes"
    ]
    assert dbg.get("min_term_ratio_guard") is True
    assert float(np.asarray(dbg["declared_nu_star"])) == pytest.approx(0.04)


def test_batched_evaluate_mu_path_valid():
    st = _ns_state(32, beta=0.05, rho=2.0, U=0.5, L=4.0, re=999.0, mu=0.2)
    assert _resolve(st, rho=2.0, U=0.5, L=4.0) == pytest.approx(0.05)
    eng = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes", "state_map": _NS_SM}],
        law_implied_audits=True,
        constants={
            "rho": 2.0,
            "U": 0.5,
            "L": 4.0,
            "implied_min_term_ratio": 0.05,
        },
    )
    reps = evaluate(eng, [st, st], weighted_norms=False)
    assert reps[0]["execution"] == "batched"
    score = reps[0].get("overall", {}).get("admissibility_score")
    if score is None:
        # Some report shapes nest overall under categories; require finite constitutive path.
        dbg = eng.compute_residuals(st)["closure_debug"][
            "dynamic_viscosity_from_re/law_momentum_navier_stokes"
        ]
        assert float(np.asarray(dbg["declared_nu_star"])) == pytest.approx(0.05)
    else:
        assert np.isfinite(score)
    dbg = eng.compute_residuals(st)["closure_debug"][
        "dynamic_viscosity_from_re/law_momentum_navier_stokes"
    ]
    assert float(np.asarray(dbg["declared_nu_star"])) == pytest.approx(0.05)
