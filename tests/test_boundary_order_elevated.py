"""Issue #46: opt-in ``order_elevated`` boundary closure (default matching unchanged)."""

from __future__ import annotations

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor.boundary_closures import (
    build_diff_matrix_1d_uniform,
    elevated_boundary_order,
    validate_boundary_closure,
)
from moju.monitor.fd_stencils import diff2_uniform


def _obs_order(e_coarse: float, e_fine: float, *, ratio: float = 2.0) -> float:
    return math.log(e_coarse / e_fine) / math.log(ratio)


def _band_and_interior_rms(err: jnp.ndarray, half: int) -> tuple[float, float]:
    e = jnp.asarray(err)
    n = int(e.shape[0])
    band = jnp.concatenate([e[:half], e[-half:]])
    interior = e[half : n - half]
    return float(jnp.sqrt(jnp.mean(jnp.square(band)))), float(
        jnp.sqrt(jnp.mean(jnp.square(interior)))
    )


def _field_and_exact_d2(name: str, x: jnp.ndarray):
    if name == "poly6":
        u = x**6
        exact = 30.0 * x**4
    elif name == "sin2pi":
        u = jnp.sin(2.0 * jnp.pi * x)
        exact = -((2.0 * jnp.pi) ** 2) * u
    elif name == "exp_sin":
        u = jnp.exp(x) * jnp.sin(jnp.pi * x)
        # u'' = e^x ((1-π^2) sin(πx) + 2π cos(πx))
        exact = jnp.exp(x) * (
            (1.0 - jnp.pi**2) * jnp.sin(jnp.pi * x) + 2.0 * jnp.pi * jnp.cos(jnp.pi * x)
        )
    else:
        raise ValueError(name)
    return u, exact


def _best_obs_order(errs: list[float]) -> float:
    """Best consecutive observed order; treat near-exact series as +inf."""
    if max(errs) < 1e-9:
        # Polynomial rows that are exact up to float64 noise.
        return float("inf")
    best = -1.0
    for a, b in zip(errs[:-1], errs[1:]):
        if a < 1e-12 and b < 1e-12:
            return float("inf")
        if b < 1e-30 or a < 1e-30:
            continue
        best = max(best, _obs_order(a, b))
    return best


@pytest.mark.parametrize("name", ["poly6", "sin2pi", "exp_sin"])
@pytest.mark.parametrize(
    "closure,bound_min,int_min",
    [
        ("matching", 3.5, 3.5),
        ("order_elevated", 5.5, 3.5),
    ],
)
def test_analytic_d2_convergence_orders(name, closure, bound_min, int_min):
    """Pass criteria from docs/design/issue-46-boundary-derivatives-test-plan.md §A."""
    half = 2  # (fd_order+1)//2 for order 4
    grids = (32, 64, 128, 256)
    e_b, e_i = [], []
    for n in grids:
        x = jnp.linspace(0.0, 1.0, n)
        h = float(x[1] - x[0])
        u, exact = _field_and_exact_d2(name, x)
        approx = diff2_uniform(u, h, order=4, boundary_closure=closure)
        eb, ei = _band_and_interior_rms(jnp.abs(approx - exact), half)
        e_b.append(eb)
        e_i.append(ei)
    # Best consecutive pair among the planned grids (avoids roundoff floor at 256).
    ob = _best_obs_order(e_b)
    oi = _best_obs_order(e_i)
    assert ob >= bound_min, f"{name}/{closure} boundary order {ob}, errs={e_b}"
    assert oi >= int_min, f"{name}/{closure} interior order {oi}, errs={e_i}"


def test_elevated_boundary_order_map():
    assert elevated_boundary_order(2) == 4
    assert elevated_boundary_order(4) == 6
    assert elevated_boundary_order(6) == 8
    assert validate_boundary_closure("order_elevated") == "order_elevated"


def test_matching_matrix_fingerprint_unchanged():
    """§C.2 pre-change fingerprint; default matching must stay bit-identical."""
    n, h = 32, 1.0 / 31.0
    D, _ = build_diff_matrix_1d_uniform(
        n, h, deriv_order=2, order=4, boundary_closure="matching"
    )
    D = np.asarray(D, dtype=np.float64)
    # Pre-change values from origin/main before this branch (12 significant digits).
    assert abs(float(np.sum(np.abs(D))) - 254024.33333333334) < 1e-8
    assert abs(float(np.sum(D**2)) - 1540022574.2222228) < 1e-4


@pytest.mark.xfail(
    strict=True,
    reason=(
        "issue-46 test plan §B.1 remains FAIL: at N=65536 the stand-in endpoint "
        "error is float64 roundoff-limited (∝ Σ|c_k|/h²); order_elevated cannot "
        "meet 1.46e-6 and can be worse than matching. See "
        "docs/design/issue-46-fd-roundoff/ and test-plan §E."
    ),
)
def test_motivating_standin_endpoint_elevated_within_allowance():
    """§B.1: order_elevated endpoint error ≤ 1.46e-6 on N=65536 stand-in."""
    n = 65536
    allowance = 1.46e-6
    x = jnp.arange(n, dtype=jnp.float64) / float(n)
    h = float(x[1] - x[0])
    u = jnp.sin(2.0 * jnp.pi * x) + 0.5 * jnp.cos(4.0 * jnp.pi * x)
    exact = (
        -((2.0 * jnp.pi) ** 2) * jnp.sin(2.0 * jnp.pi * x)
        - 0.5 * ((4.0 * jnp.pi) ** 2) * jnp.cos(4.0 * jnp.pi * x)
    )
    approx = diff2_uniform(u, h, order=4, boundary_closure="order_elevated")
    err_end = float(jnp.abs(approx[-1] - exact[-1]))
    assert err_end <= allowance, f"endpoint err {err_end} > {allowance}"


def test_motivating_standin_interior_measured_not_gated():
    """§B.3: interior miss location measured; not a pass gate."""
    n = 65536
    x = jnp.arange(n, dtype=jnp.float64) / float(n)
    h = float(x[1] - x[0])
    # Nearest node to the recorded interior miss coordinate.
    x_miss = 0.9912872314453125
    idx = int(jnp.argmin(jnp.abs(x - x_miss)))
    assert idx >= 2 and idx <= n - 3  # outside order-4 matching boundary band
    u = jnp.sin(2.0 * jnp.pi * x) + 0.5 * jnp.cos(4.0 * jnp.pi * x)
    exact = (
        -((2.0 * jnp.pi) ** 2) * jnp.sin(2.0 * jnp.pi * x)
        - 0.5 * ((4.0 * jnp.pi) ** 2) * jnp.cos(4.0 * jnp.pi * x)
    )
    for closure in ("matching", "order_elevated"):
        approx = diff2_uniform(u, h, order=4, boundary_closure=closure)
        err = float(jnp.abs(approx[idx] - exact[idx]))
        # Report-only: ensure the measurement runs; no threshold.
        assert err >= 0.0
