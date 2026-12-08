"""
§1 acceptance: per-point implied-parameter error half-widths (Moju 2.6.0 PR A).

Pre-registered criteria (docs/design/2.6.0-plan.md §1) — fixed before results:

- Coverage among truncation_reliable=True: ≥ 0.90 (float64) / ≥ 0.80 (float32)
  at **each** test grid, for Burgers Cole–Hopf, Fourier heat, and Taylor–Green.
- Sharpness median(Y / max(|ν̃−ν_true|, τ)) ≤ 10 on the **finest** grid only
  (τ = 1e-15 f64 / 1e-7 f32).
- Coarsest-grid unflagged misses (true outside ν̃±Y while truncation_reliable=True)
  ≤ 2% of reliable points, per fixture and dtype.
- Grid ceilings: finest N ≤ 1024 (f64) / ≤ 256 (f32) points per axis.

Grids stated here before execution (coarse → fine):

Burgers (periodic x, ν=0.01, κ=2π, domain x∈[0,1) endpoint-excluded):
  f64: (nx,nt) = (32,32), (128,64), (512,128); tmax=0.05
  f32: (32,32), (64,48), (128,64); tmax=0.05

Fourier heat (Dirichlet-friendly sin(πx), non-periodic):
  f64 α=0.01: (nx,nt,tmax) = (64,17,10), (128,17,10), (512,33,5)
  f32 α=0.10: (32,17,5), (40,17,5), (48,17,5)

Taylor–Green 2D (periodic, re=100 ⇒ μ=0.01; Path-A u_t + spatial FD):
  f64: N = 48, 64, 96 (per axis); t0=0.05
  f32: N = 48, 56, 72; t0=0.05
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import pytest

from moju.monitor.analytic_flows import (
    cole_hopf_burgers_1d,
    fourier_heat_1d,
    taylor_green_2d,
)
from moju.monitor.implied_error_estimates import estimate_implied_error
from moju.monitor.law_implied_diagnostics import (
    _apply_viscosity_conditioning,
    _gate_params,
    _project_scalar_coefficient,
    _safe_ratio,
)

# --- Pre-stated ladders (do not edit after first CI green without a plan amend) ---
BURGERS_F64 = [(32, 32), (128, 64), (512, 128)]
BURGERS_F32 = [(32, 32), (64, 48), (128, 64)]
BURGERS_TMAX = 0.05
BURGERS_NU = 0.01

FOURIER_F64 = [(64, 17, 10.0), (128, 17, 10.0), (512, 33, 5.0)]
FOURIER_F32 = [(32, 17, 5.0), (40, 17, 5.0), (48, 17, 5.0)]
FOURIER_ALPHA_F64 = 0.01
FOURIER_ALPHA_F32 = 0.10

TG_F64 = [48, 64, 96]
TG_F32 = [48, 56, 72]
TG_RE = 100.0
TG_T0 = 0.05


def _legacy_finite_mask_quotient(value: jnp.ndarray, den: jnp.ndarray) -> jnp.ndarray:
    """Mirror _safe_ratio finite set: usable points under legacy quotient masking."""
    v = jnp.asarray(value)
    d = jnp.asarray(den)
    abs_den = jnp.abs(d)
    scale = jnp.max(jnp.where(jnp.isfinite(abs_den), abs_den, 0.0))
    floor = jnp.maximum(1e-30, 1e-9 * scale)
    return jnp.isfinite(v) & jnp.isfinite(d) & (abs_den > floor)


def _metrics(true: float, value, y, reliable, legacy_finite, *, dtype):
    value = jnp.asarray(value)
    y = jnp.asarray(y)
    reliable = jnp.asarray(reliable, dtype=bool)
    legacy_finite = jnp.asarray(legacy_finite, dtype=bool)
    # §1: metrics over points finite under legacy masks AND truncation_reliable.
    mask = reliable & legacy_finite & jnp.isfinite(value) & jnp.isfinite(y)
    n = int(jnp.sum(mask))
    if n == 0:
        return {
            "n_reliable_legacy": 0,
            "coverage": float("nan"),
            "unflagged_miss_rate": float("nan"),
            "sharpness": float("nan"),
        }
    covered = jnp.abs(value - true) <= y
    n_cov = int(jnp.sum(covered & mask))
    n_miss = int(jnp.sum((~covered) & mask))
    tau = 1e-15 if dtype == jnp.float64 else 1e-7
    ratio = y / jnp.maximum(jnp.abs(value - true), tau)
    sharpness = float(jnp.median(ratio[mask]))
    return {
        "n_reliable_legacy": n,
        "coverage": n_cov / n,
        "unflagged_miss_rate": n_miss / n,
        "sharpness": sharpness,
        "n_covered": n_cov,
        "n_miss": n_miss,
    }


def _assert_ladder(results, *, dtype, fixture: str):
    cov_min = 0.90 if dtype == jnp.float64 else 0.80
    for i, m in enumerate(results):
        assert m["n_reliable_legacy"] > 0, f"{fixture} grid[{i}]: no reliable points"
        assert m["coverage"] >= cov_min - 1e-12, (
            f"{fixture} grid[{i}] coverage {m['coverage']:.4f} < {cov_min}"
        )
    # Coarsest unflagged miss hygiene
    coarse = results[0]
    assert coarse["unflagged_miss_rate"] <= 0.02 + 1e-12, (
        f"{fixture} coarsest unflagged miss {coarse['unflagged_miss_rate']:.4f} > 0.02 "
        f"(misses={coarse.get('n_miss')}, n={coarse['n_reliable_legacy']})"
    )
    # Sharpness on finest only
    fine = results[-1]
    assert fine["sharpness"] <= 10.0 + 1e-12, (
        f"{fixture} finest sharpness {fine['sharpness']:.4f} > 10"
    )


def _burgers_ladder(grids, dtype):
    out = []
    for nx, nt in grids:
        assert nx <= (1024 if dtype == jnp.float64 else 256)
        assert nt <= (1024 if dtype == jnp.float64 else 256)
        x = jnp.linspace(0.0, 1.0, nx, endpoint=False).astype(dtype)
        t = jnp.linspace(0.0, BURGERS_TMAX, nt).astype(dtype)
        Tm, Xm = jnp.meshgrid(t, x, indexing="ij")
        fields = cole_hopf_burgers_1d(Xm, Tm, nu=BURGERS_NU)
        state = {
            "u": fields["u"].astype(dtype),
            "x": x,
            "t": t,
        }
        est = estimate_implied_error(
            state, {}, law_name="burgers_equation", fd_order=4, periodic=True
        )
        assert est is not None
        # Legacy LSQ finite mask: reusable points where basis is not tiny.
        u_s = jnp.asarray(state["u"])[..., 0]
        # Reconstruct basis magnitude proxy from estimate value finiteness + maker gate style.
        from moju.monitor.implied_error_estimates import probe_derivative_channel

        hx = float(x[1] - x[0])
        ht = float(t[1] - t[0])
        _, _, _ = probe_derivative_channel(
            u_s, hx, deriv_order=2, fd_order=4, axis=-1, periodic=True
        )
        u_xx, _, _ = probe_derivative_channel(
            u_s, hx, deriv_order=2, fd_order=4, axis=-1, periodic=True
        )
        u_x, _, _ = probe_derivative_channel(
            u_s, hx, deriv_order=1, fd_order=4, axis=-1, periodic=True
        )
        u_t, _, _ = probe_derivative_channel(
            u_s, ht, deriv_order=1, fd_order=4, axis=0, periodic=False
        )
        rhs = (u_t + u_s * u_x)[..., None]
        basis = u_xx[..., None]
        beta = _project_scalar_coefficient(rhs, basis)
        # Per-point legacy finite set (term-fraction gate), ignoring global NI kill
        # so §1 coverage is not vacuous on coarse grids.
        thr, fit_thr, min_frac, min_count = _gate_params(
            {"implied_min_identifiable_count": 1, "implied_min_identifiable_fraction": 0.0}
        )
        beta_m, _, meta = _apply_viscosity_conditioning(
            beta,
            rhs,
            basis,
            [u_t[..., None], (u_s * u_x)[..., None]],
            term_threshold=thr,
            fit_threshold=fit_thr,
            min_frac=min_frac,
            min_count=min_count,
        )
        mask = meta.get("identifiable_mask", meta.get("identifiable", True))
        legacy = jnp.asarray(mask, dtype=bool) & jnp.isfinite(beta_m)
        out.append(
            _metrics(
                BURGERS_NU,
                est.value,
                est.error_half_width,
                est.truncation_reliable,
                legacy,
                dtype=dtype,
            )
        )
    return out


def _fourier_ladder(grids, dtype, alpha):
    out = []
    for nx, nt, tmax in grids:
        assert nx <= (1024 if dtype == jnp.float64 else 256)
        assert nt <= (1024 if dtype == jnp.float64 else 256)
        x = jnp.linspace(0.0, 1.0, nx).astype(dtype)
        t = jnp.linspace(0.0, float(tmax), nt).astype(dtype)
        Tm, Xm = jnp.meshgrid(t, x, indexing="ij")
        fields = fourier_heat_1d(Xm, Tm, alpha=alpha)
        state = {"T": fields["T"].astype(dtype), "x": x, "t": t}
        est = estimate_implied_error(
            state, {}, law_name="fourier_conduction", fd_order=4, periodic=False
        )
        assert est is not None
        # Legacy safe-ratio mask on FD quotient using estimate channels.
        from moju.monitor.implied_error_estimates import probe_derivative_channel

        hx = float(x[1] - x[0])
        ht = float(t[1] - t[0])
        T = state["T"]
        T_xx, _, _ = probe_derivative_channel(
            T, hx, deriv_order=2, fd_order=4, axis=-1, periodic=False
        )
        T_t, _, _ = probe_derivative_channel(
            T, ht, deriv_order=1, fd_order=4, axis=0, periodic=False
        )
        alpha_hat = _safe_ratio(T_t, T_xx)
        legacy = _legacy_finite_mask_quotient(alpha_hat, T_xx)
        out.append(
            _metrics(
                alpha,
                est.value,
                est.error_half_width,
                est.truncation_reliable,
                legacy,
                dtype=dtype,
            )
        )
    return out


def _tg_ladder(ns, dtype):
    out = []
    mu_true = 1.0 / TG_RE
    for n in ns:
        assert n <= (1024 if dtype == jnp.float64 else 256)
        x = jnp.linspace(0.0, 2.0 * jnp.pi, n, endpoint=False).astype(dtype)
        X, Y = jnp.meshgrid(x, x, indexing="ij")
        fields = taylor_green_2d(X, Y, jnp.asarray(TG_T0, dtype=dtype), re=TG_RE)
        state = {
            "u": fields["u"].astype(dtype),
            "u_t": fields["u_t"].astype(dtype),
            "p": fields["p"].astype(dtype),
            "x": x,
            "y": x,
        }
        constants = {"rho": 1.0, "U": 1.0, "L": 1.0}
        est = estimate_implied_error(
            state,
            constants,
            law_name="momentum_navier_stokes",
            fd_order=4,
            periodic=True,
        )
        assert est is not None
        # Legacy viscosity conditioning on FD LSQ value.
        from moju.monitor.implied_error_estimates import strided_diff_uniform

        hx = float(x[1] - x[0])
        u0 = state["u"][..., 0]
        u1 = state["u"][..., 1]
        u0x = strided_diff_uniform(
            u0, hx, stride=1, deriv_order=1, fd_order=4, axis=0, periodic=True
        )
        u0y = strided_diff_uniform(
            u0, hx, stride=1, deriv_order=1, fd_order=4, axis=1, periodic=True
        )
        u1x = strided_diff_uniform(
            u1, hx, stride=1, deriv_order=1, fd_order=4, axis=0, periodic=True
        )
        u1y = strided_diff_uniform(
            u1, hx, stride=1, deriv_order=1, fd_order=4, axis=1, periodic=True
        )
        lap0 = strided_diff_uniform(
            u0, hx, stride=1, deriv_order=2, fd_order=4, axis=0, periodic=True
        ) + strided_diff_uniform(
            u0, hx, stride=1, deriv_order=2, fd_order=4, axis=1, periodic=True
        )
        lap1 = strided_diff_uniform(
            u1, hx, stride=1, deriv_order=2, fd_order=4, axis=0, periodic=True
        ) + strided_diff_uniform(
            u1, hx, stride=1, deriv_order=2, fd_order=4, axis=1, periodic=True
        )
        px = strided_diff_uniform(
            state["p"], hx, stride=1, deriv_order=1, fd_order=4, axis=0, periodic=True
        )
        py = strided_diff_uniform(
            state["p"], hx, stride=1, deriv_order=1, fd_order=4, axis=1, periodic=True
        )
        adv = jnp.stack(
            [u0 * u0x + u1 * u0y, u0 * u1x + u1 * u1y], axis=-1
        )
        rhs = state["u_t"] + adv + jnp.stack([px, py], axis=-1)
        lap = jnp.stack([lap0, lap1], axis=-1)
        beta = _project_scalar_coefficient(rhs, lap)
        thr, fit_thr, min_frac, min_count = _gate_params(
            {"implied_min_identifiable_count": 1, "implied_min_identifiable_fraction": 0.0}
        )
        beta_m, _, meta = _apply_viscosity_conditioning(
            beta,
            rhs,
            lap,
            [state["u_t"], adv, jnp.stack([px, py], axis=-1)],
            term_threshold=thr,
            fit_threshold=fit_thr,
            min_frac=min_frac,
            min_count=min_count,
        )
        mask = meta.get("identifiable_mask", meta.get("identifiable", True))
        legacy = jnp.asarray(mask, dtype=bool) & jnp.isfinite(beta_m)
        out.append(
            _metrics(
                mu_true,
                est.value,
                est.error_half_width,
                est.truncation_reliable,
                legacy,
                dtype=dtype,
            )
        )
    return out


def test_section1_burgers_f64():
    results = _burgers_ladder(BURGERS_F64, jnp.float64)
    _assert_ladder(results, dtype=jnp.float64, fixture="burgers_f64")


def test_section1_burgers_f32():
    results = _burgers_ladder(BURGERS_F32, jnp.float32)
    _assert_ladder(results, dtype=jnp.float32, fixture="burgers_f32")


def test_section1_fourier_f64():
    results = _fourier_ladder(FOURIER_F64, jnp.float64, FOURIER_ALPHA_F64)
    _assert_ladder(results, dtype=jnp.float64, fixture="fourier_f64")


def test_section1_fourier_f32():
    results = _fourier_ladder(FOURIER_F32, jnp.float32, FOURIER_ALPHA_F32)
    _assert_ladder(results, dtype=jnp.float32, fixture="fourier_f32")


def test_section1_taylor_green_f64():
    results = _tg_ladder(TG_F64, jnp.float64)
    _assert_ladder(results, dtype=jnp.float64, fixture="tg_f64")


def test_section1_taylor_green_f32():
    results = _tg_ladder(TG_F32, jnp.float32)
    _assert_ladder(results, dtype=jnp.float32, fixture="tg_f32")


def test_cole_hopf_helper_satisfies_burgers():
    nx, nt = 64, 32
    x = jnp.linspace(0.0, 1.0, nx, endpoint=False)
    t = jnp.linspace(0.0, 0.1, nt)
    Tm, Xm = jnp.meshgrid(t, x, indexing="ij")
    f = cole_hopf_burgers_1d(Xm, Tm, nu=0.01)
    u = f["u"][..., 0]
    res = f["u_t"][..., 0] + u * f["u_grad"][..., 0, 0] - 0.01 * f["u_laplacian"][..., 0]
    assert float(jnp.max(jnp.abs(res))) < 1e-12


def test_implied_error_estimates_default_off_on_monitor_config():
    from moju.monitor.config import MonitorConfig

    cfg = MonitorConfig()
    assert cfg.implied_error_estimates is False
    d = cfg.to_dict()
    assert d.get("implied_error_estimates") is False
