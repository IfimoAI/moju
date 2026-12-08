"""
§1b acceptance: windowed / graded reliability (Moju 2.6.0 PR A2).

Pre-registered criteria (docs/design/2.6.0-plan.md §1b) — fixed before results.

A. Analytic regression: §1 coverage / finest sharpness / coarsest unflagged-miss
   over reliability==clean (truncation_reliable), safety-adjusted Y. Same ladders.

B. Realistic fixtures (seeds / k-list stated here before execution):
   - Float32-level noise: σ = 2^{-23} · max|field|; ground truth ν_true.
   - Band-limited multi-scale: A=0.02, 8 cosine modes; ground truth ν_exact
     from analytic derivatives of (analytic + δ). Exclude (c1)-singular exact
     denominators from coverage/sharpness; report them separately.
   Coverage (clean∪inflated): ≥0.90 f64 / ≥0.80 f32 at each grid.
   Usable fraction (clean∪inflated among legacy-finite): ≥0.80 on finest.
   Sharpness clean ≤10 / inflated ≤30 on finest.

C. Held-out Burgers case study: documented only (see design note).

Go/no-go (realistic finest grids only): error-based vs legacy on (a)(b)(c);
ship PR B only if error-based (a)≥ (b)≤ (c)≤ legacy on every cell.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor.analytic_flows import (
    cole_hopf_burgers_1d,
    fourier_heat_1d,
    taylor_green_2d,
)
from moju.monitor.implied_error_estimates import (
    RELIABILITY_CLEAN,
    RELIABILITY_INFLATED,
    RELIABILITY_UNRELIABLE,
    estimate_implied_error,
    probe_derivative_channel,
    strided_diff_uniform,
)
from moju.monitor.law_implied_diagnostics import (
    _apply_viscosity_conditioning,
    _gate_params,
    _project_scalar_coefficient,
    _safe_ratio,
)

# --- ladders (same as §1; stated again before execution) ---
BURGERS_F64 = [(32, 32), (128, 64), (512, 128)]
BURGERS_F32 = [(32, 32), (64, 48), (128, 64)]
BURGERS_TMAX = 0.05
BURGERS_NU = 0.01
BURGERS_KAPPA = 2.0 * float(jnp.pi)

FOURIER_F64 = [(64, 17, 10.0), (128, 17, 10.0), (512, 33, 5.0)]
FOURIER_F32 = [(32, 17, 5.0), (40, 17, 5.0), (48, 17, 5.0)]
FOURIER_ALPHA_F64 = 0.01
FOURIER_ALPHA_F32 = 0.10
FOURIER_KAPPA = float(jnp.pi)

TG_F64 = [48, 64, 96]
TG_F32 = [48, 56, 72]
TG_RE = 100.0
TG_T0 = 0.05
TG_MU = 1.0 / TG_RE

# --- realistic fixture knobs (fixed before results) ---
NOISE_SEED = 20261208
SPECTRAL_SEED = 20261209
SPECTRAL_A = 0.02
# k_m / k_fundamental spanning 4×..16× (8 modes)
K_MULT = (4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
DEN_SINGULAR_FRAC = 1e-4
REL_ERR_GATE = 0.5

def _weak_universe(value, den):
    """Finite ν̃ with non-tiny denominator (safe-ratio style pool)."""
    v = jnp.asarray(value)
    d = jnp.asarray(den)
    abs_den = jnp.abs(d)
    scale = jnp.max(jnp.where(jnp.isfinite(abs_den), abs_den, 0.0))
    floor = jnp.maximum(1e-30, 1e-9 * scale)
    return jnp.isfinite(v) & jnp.isfinite(d) & (abs_den > floor)



def _tau(dtype):
    return 1e-15 if dtype == jnp.float64 else 1e-7


def _legacy_finite_mask_quotient(value, den):
    v = jnp.asarray(value)
    d = jnp.asarray(den)
    abs_den = jnp.abs(d)
    scale = jnp.max(jnp.where(jnp.isfinite(abs_den), abs_den, 0.0))
    floor = jnp.maximum(1e-30, 1e-9 * scale)
    return jnp.isfinite(v) & jnp.isfinite(d) & (abs_den > floor)


def _spectral_1d(x, *, amp_scale: float, k0: float, seed: int, dtype):
    """Band-limited δ(x); returns δ, δ_x, δ_xx (broadcastable with x)."""
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.0, 1.0, size=len(K_MULT))
    c = c / (np.sqrt(np.mean(c**2)) + 1e-30)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(K_MULT))
    x_a = jnp.asarray(x)
    delta = jnp.zeros_like(x_a, dtype=dtype)
    delta_x = jnp.zeros_like(x_a, dtype=dtype)
    delta_xx = jnp.zeros_like(x_a, dtype=dtype)
    A = float(SPECTRAL_A) * float(amp_scale)
    for m, (km, cm, ph) in enumerate(zip(K_MULT, c, phases)):
        k = float(km) * float(k0)
        arg = k * x_a + float(ph)
        delta = delta + float(cm) * jnp.cos(arg)
        delta_x = delta_x - float(cm) * k * jnp.sin(arg)
        delta_xx = delta_xx - float(cm) * (k**2) * jnp.cos(arg)
    return A * delta, A * delta_x, A * delta_xx


def _spectral_2d(X, Y, *, amp_scale: float, seed: int, dtype):
    """2D band-limited δ(x,y); returns δ, δ_x, δ_y, δ_xx, δ_yy."""
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.0, 1.0, size=len(K_MULT))
    c = c / (np.sqrt(np.mean(c**2)) + 1e-30)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(K_MULT))
    # direction angles for wavevectors
    thetas = rng.uniform(0.0, 2.0 * np.pi, size=len(K_MULT))
    Xa = jnp.asarray(X)
    Ya = jnp.asarray(Y)
    delta = jnp.zeros_like(Xa, dtype=dtype)
    dx = jnp.zeros_like(Xa, dtype=dtype)
    dy = jnp.zeros_like(Xa, dtype=dtype)
    dxx = jnp.zeros_like(Xa, dtype=dtype)
    dyy = jnp.zeros_like(Xa, dtype=dtype)
    A = float(SPECTRAL_A) * float(amp_scale)
    for km, cm, ph, th in zip(K_MULT, c, phases, thetas):
        k = float(km)  # fundamental |k|=1 for TG
        kx = k * float(np.cos(th))
        ky = k * float(np.sin(th))
        arg = kx * Xa + ky * Ya + float(ph)
        delta = delta + float(cm) * jnp.cos(arg)
        dx = dx - float(cm) * kx * jnp.sin(arg)
        dy = dy - float(cm) * ky * jnp.sin(arg)
        dxx = dxx - float(cm) * (kx**2) * jnp.cos(arg)
        dyy = dyy - float(cm) * (ky**2) * jnp.cos(arg)
    return A * delta, A * dx, A * dy, A * dxx, A * dyy


def _gaussian_noise(shape, *, amp_scale: float, seed: int, dtype):
    rng = np.random.default_rng(seed)
    sigma = (2.0**-23) * float(amp_scale)
    noise = rng.normal(0.0, sigma, size=shape)
    return jnp.asarray(noise, dtype=dtype)


def _usable_and_metrics(
    *,
    value,
    y,
    reliability,
    legacy,
    nu_ref,
    den_exact,
    dtype,
    exclude_singular: bool,
):
    value = jnp.asarray(value)
    y = jnp.asarray(y)
    rel = jnp.asarray(reliability)
    legacy = jnp.asarray(legacy, dtype=bool)
    nu_ref = jnp.asarray(nu_ref)
    den_exact = jnp.asarray(den_exact)
    tau = _tau(dtype)

    abs_den = jnp.abs(den_exact)
    den_scale = jnp.max(jnp.where(jnp.isfinite(abs_den), abs_den, 0.0))
    singular = jnp.isfinite(abs_den) & (abs_den <= DEN_SINGULAR_FRAC * den_scale)

    usable = legacy & ((rel == RELIABILITY_CLEAN) | (rel == RELIABILITY_INFLATED))
    usable_frac = float(jnp.sum(usable) / jnp.maximum(jnp.sum(legacy), 1))

    eligible = usable & jnp.isfinite(value) & jnp.isfinite(y) & jnp.isfinite(nu_ref)
    if exclude_singular:
        eligible = eligible & (~singular)

    n_el = int(jnp.sum(eligible))
    if n_el == 0:
        coverage = float("nan")
    else:
        covered = jnp.abs(value - nu_ref) <= y
        coverage = float(jnp.sum(covered & eligible) / n_el)

    def _sharp(code):
        m = eligible & (rel == code)
        if int(jnp.sum(m)) == 0:
            return float("nan"), 0
        ratio = y / jnp.maximum(jnp.abs(value - nu_ref), tau)
        return float(jnp.median(ratio[m])), int(jnp.sum(m))

    sharp_c, n_c = _sharp(RELIABILITY_CLEAN)
    sharp_i, n_i = _sharp(RELIABILITY_INFLATED)
    return {
        "usable_frac": usable_frac,
        "coverage": coverage,
        "sharpness_clean": sharp_c,
        "sharpness_inflated": sharp_i,
        "n_eligible": n_el,
        "n_clean_elig": n_c,
        "n_inflated_elig": n_i,
        "n_singular": int(jnp.sum(singular & usable)),
        "n_legacy": int(jnp.sum(legacy)),
        "frac_clean": float(jnp.mean(rel == RELIABILITY_CLEAN)),
        "frac_inflated": float(jnp.mean(rel == RELIABILITY_INFLATED)),
        "frac_unreliable": float(jnp.mean(rel == RELIABILITY_UNRELIABLE)),
    }


def _burgers_legacy(u_s, x, t):
    hx = float(x[1] - x[0])
    ht = float(t[1] - t[0])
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
    return legacy, u_xx, beta_m


def _go_nogo_counts(
    *,
    value,
    y,
    reliability,
    legacy_ident,
    universe,
    nu_ref,
    den_ref,
    dtype,
    mode: str,
):
    """mode: 'legacy' | 'error_based'.

    ``universe`` = weak finite maker pool (finite ν̃ + non-tiny denominator).
    ``legacy_ident`` = term-fraction / viscosity-conditioning identifiable mask.
    Both gates are scored as fractions of the same ``universe`` for (a).
    """
    value = jnp.asarray(value)
    y = jnp.asarray(y)
    rel = jnp.asarray(reliability)
    legacy_ident = jnp.asarray(legacy_ident, dtype=bool)
    universe = jnp.asarray(universe, dtype=bool)
    nu_ref = jnp.asarray(nu_ref)
    den_ref = jnp.asarray(den_ref)
    tau = _tau(dtype)

    if mode == "legacy":
        ident = universe & legacy_ident & jnp.isfinite(value)
    else:
        usable = (rel == RELIABILITY_CLEAN) | (rel == RELIABILITY_INFLATED)
        rel_ok = jnp.isfinite(y) & jnp.isfinite(value) & (
            y / jnp.maximum(jnp.abs(value), tau) <= REL_ERR_GATE
        )
        ident = universe & usable & rel_ok

    n_legacy = int(jnp.sum(universe))
    n_ident = int(jnp.sum(ident))
    a = n_ident / max(n_legacy, 1)
    if n_ident == 0:
        b = float("nan")
    else:
        b = float(
            jnp.median(
                jnp.abs(value[ident] - nu_ref[ident])
                / jnp.maximum(jnp.abs(nu_ref[ident]), tau)
            )
        )
    abs_den = jnp.abs(den_ref)
    den_scale = jnp.max(jnp.where(jnp.isfinite(abs_den), abs_den, 0.0))
    c1 = ident & jnp.isfinite(abs_den) & (abs_den <= DEN_SINGULAR_FRAC * den_scale)
    c2 = ident & (
        jnp.abs(value - nu_ref) / jnp.maximum(jnp.abs(nu_ref), tau) > 1.0
    )
    c = int(jnp.sum(c1 | c2))
    return {"a": a, "b": b, "c": c, "n_ident": n_ident, "n_legacy": n_legacy}


# ----- Analytic §1 regression (clean-only) -----
def test_section1b_analytic_regression_via_section1_module():
    """Re-run §1 ladder assertions on all fixtures; aggregate failures."""
    from tests.test_implied_error_estimates_section1 import (
        _assert_ladder,
        _burgers_ladder,
        _fourier_ladder,
        _tg_ladder,
        BURGERS_F32 as B32,
        BURGERS_F64 as B64,
        FOURIER_F32 as F32,
        FOURIER_F64 as F64,
        FOURIER_ALPHA_F32 as FA32,
        FOURIER_ALPHA_F64 as FA64,
        TG_F32 as T32,
        TG_F64 as T64,
    )

    failures = []
    for name, fn, dt in [
        ("burgers_f64", lambda: _burgers_ladder(B64, jnp.float64), jnp.float64),
        ("burgers_f32", lambda: _burgers_ladder(B32, jnp.float32), jnp.float32),
        ("fourier_f64", lambda: _fourier_ladder(F64, jnp.float64, FA64), jnp.float64),
        ("fourier_f32", lambda: _fourier_ladder(F32, jnp.float32, FA32), jnp.float32),
        ("tg_f64", lambda: _tg_ladder(T64, jnp.float64), jnp.float64),
        ("tg_f32", lambda: _tg_ladder(T32, jnp.float32), jnp.float32),
    ]:
        r = fn()
        try:
            _assert_ladder(r, dtype=dt, fixture=name)
            print(f"PASS {name}", [(round(m["coverage"], 4), round(m["sharpness"], 4), m["n_reliable_legacy"]) for m in r])
        except AssertionError as e:
            failures.append(str(e))
            print(f"FAIL {name}: {e}")
    assert not failures, "; ".join(failures)


def _run_burgers_realistic(grids, dtype, *, family: str):
    out = []
    go = []
    for nx, nt in grids:
        x = jnp.linspace(0.0, 1.0, nx, endpoint=False).astype(dtype)
        t = jnp.linspace(0.0, BURGERS_TMAX, nt).astype(dtype)
        Tm, Xm = jnp.meshgrid(t, x, indexing="ij")
        base = cole_hopf_burgers_1d(Xm, Tm, nu=BURGERS_NU, kappa=BURGERS_KAPPA)
        u0 = base["u"].astype(dtype)[..., 0]
        amp = float(jnp.max(jnp.abs(u0)))
        if family == "noise":
            u = u0 + _gaussian_noise(u0.shape, amp_scale=amp, seed=NOISE_SEED + nx, dtype=dtype)
            nu_ref = jnp.full(u.shape, BURGERS_NU, dtype=dtype)
            den_exact = base["u_laplacian"].astype(dtype)[..., 0]
            exclude = False
        else:
            # δ(x) only — broadcast over t
            d, dx, dxx = _spectral_1d(
                x, amp_scale=amp, k0=BURGERS_KAPPA, seed=SPECTRAL_SEED + nx, dtype=dtype
            )
            d = d[None, :]
            dx = dx[None, :]
            dxx = dxx[None, :]
            u = u0 + d
            u_t = base["u_t"].astype(dtype)[..., 0]  # δ_t = 0
            u_x = base["u_grad"].astype(dtype)[..., 0, 0] + dx
            u_xx = base["u_laplacian"].astype(dtype)[..., 0] + dxx
            nu_ref = (u_t + u * u_x) / u_xx
            den_exact = u_xx
            exclude = True
        state = {"u": u[..., None], "x": x, "t": t}
        est = estimate_implied_error(
            state, {}, law_name="burgers_equation", fd_order=4, periodic=True
        )
        assert est is not None
        legacy, u_xx_fd, beta_m = _burgers_legacy(u, x, t)
        den_fd = u_xx_fd
        metrics = _usable_and_metrics(
            value=est.value,
            y=est.error_half_width,
            reliability=est.reliability,
            legacy=legacy,
            nu_ref=nu_ref,
            den_exact=den_exact if family == "spectral" else den_fd,
            dtype=dtype,
            exclude_singular=exclude,
        )
        metrics["grid"] = (nx, nt)
        out.append(metrics)
        # go/no-go on finest only collected by caller
        den_for_u = den_exact if family == "spectral" else den_fd
        universe = _weak_universe(est.value, den_for_u)
        g_legacy = _go_nogo_counts(
            value=est.value,
            y=est.error_half_width,
            reliability=est.reliability,
            legacy_ident=legacy,
            universe=universe,
            nu_ref=nu_ref,
            den_ref=den_for_u,
            dtype=dtype,
            mode="legacy",
        )
        g_err = _go_nogo_counts(
            value=est.value,
            y=est.error_half_width,
            reliability=est.reliability,
            legacy_ident=legacy,
            universe=universe,
            nu_ref=nu_ref,
            den_ref=den_for_u,
            dtype=dtype,
            mode="error_based",
        )
        go.append({"legacy": g_legacy, "error_based": g_err, "grid": (nx, nt)})
    return out, go


def _run_fourier_realistic(grids, dtype, alpha, *, family: str):
    out, go = [], []
    for nx, nt, tmax in grids:
        x = jnp.linspace(0.0, 1.0, nx).astype(dtype)
        t = jnp.linspace(0.0, float(tmax), nt).astype(dtype)
        Tm, Xm = jnp.meshgrid(t, x, indexing="ij")
        base = fourier_heat_1d(Xm, Tm, alpha=alpha, kappa=FOURIER_KAPPA)
        T0 = base["T"].astype(dtype)
        amp = float(jnp.max(jnp.abs(T0)))
        if family == "noise":
            T = T0 + _gaussian_noise(T0.shape, amp_scale=amp, seed=NOISE_SEED + nx, dtype=dtype)
            nu_ref = jnp.full(T.shape, alpha, dtype=dtype)
            den_exact = base["T_xx"].astype(dtype)
            exclude = False
        else:
            d, dx, dxx = _spectral_1d(
                x, amp_scale=amp, k0=FOURIER_KAPPA, seed=SPECTRAL_SEED + nx, dtype=dtype
            )
            d = d[None, :]
            dxx = dxx[None, :]
            T = T0 + d
            T_t = base["T_t"].astype(dtype)
            T_xx = base["T_xx"].astype(dtype) + dxx
            nu_ref = T_t / T_xx
            den_exact = T_xx
            exclude = True
        state = {"T": T, "x": x, "t": t}
        est = estimate_implied_error(
            state, {}, law_name="fourier_conduction", fd_order=4, periodic=False
        )
        assert est is not None
        hx = float(x[1] - x[0])
        ht = float(t[1] - t[0])
        T_xx_fd, _, _ = probe_derivative_channel(
            T, hx, deriv_order=2, fd_order=4, axis=-1, periodic=False
        )
        T_t_fd, _, _ = probe_derivative_channel(
            T, ht, deriv_order=1, fd_order=4, axis=0, periodic=False
        )
        alpha_hat = _safe_ratio(T_t_fd, T_xx_fd)
        legacy = _legacy_finite_mask_quotient(alpha_hat, T_xx_fd)
        metrics = _usable_and_metrics(
            value=est.value,
            y=est.error_half_width,
            reliability=est.reliability,
            legacy=legacy,
            nu_ref=nu_ref,
            den_exact=den_exact if family == "spectral" else T_xx_fd,
            dtype=dtype,
            exclude_singular=exclude,
        )
        metrics["grid"] = (nx, nt, tmax)
        out.append(metrics)
        go.append(
            {
                "grid": (nx, nt, tmax),
                "legacy": _go_nogo_counts(
                    value=est.value,
                    y=est.error_half_width,
                    reliability=est.reliability,
                    legacy_ident=legacy,
                    universe=_weak_universe(
                        est.value, den_exact if family == "spectral" else T_xx_fd
                    ),
                    nu_ref=nu_ref,
                    den_ref=den_exact if family == "spectral" else T_xx_fd,
                    dtype=dtype,
                    mode="legacy",
                ),
                "error_based": _go_nogo_counts(
                    value=est.value,
                    y=est.error_half_width,
                    reliability=est.reliability,
                    legacy_ident=legacy,
                    universe=_weak_universe(
                        est.value, den_exact if family == "spectral" else T_xx_fd
                    ),
                    nu_ref=nu_ref,
                    den_ref=den_exact if family == "spectral" else T_xx_fd,
                    dtype=dtype,
                    mode="error_based",
                ),
            }
        )
    return out, go


def _run_tg_realistic(ns, dtype, *, family: str):
    out, go = [], []
    for n in ns:
        x = jnp.linspace(0.0, 2.0 * jnp.pi, n, endpoint=False).astype(dtype)
        X, Y = jnp.meshgrid(x, x, indexing="ij")
        base = taylor_green_2d(X, Y, jnp.asarray(TG_T0, dtype=dtype), re=TG_RE)
        u0 = base["u"].astype(dtype)
        p0 = base["p"].astype(dtype)
        amp_u = float(jnp.max(jnp.abs(u0)))
        amp_p = float(jnp.max(jnp.abs(p0)))
        if family == "noise":
            u = u0 + _gaussian_noise(
                u0.shape, amp_scale=amp_u, seed=NOISE_SEED + n, dtype=dtype
            )
            p = p0 + _gaussian_noise(
                p0.shape, amp_scale=amp_p, seed=NOISE_SEED + n + 1, dtype=dtype
            )
            u_t = base["u_t"].astype(dtype)
            nu_ref = jnp.full(u.shape[:2], TG_MU, dtype=dtype)
            den_exact = jnp.linalg.norm(base["u_laplacian"].astype(dtype), axis=-1)
            exclude = False
        else:
            d0, d0x, d0y, d0xx, d0yy = _spectral_2d(
                X, Y, amp_scale=amp_u, seed=SPECTRAL_SEED + n, dtype=dtype
            )
            d1, d1x, d1y, d1xx, d1yy = _spectral_2d(
                X, Y, amp_scale=amp_u, seed=SPECTRAL_SEED + n + 11, dtype=dtype
            )
            dp, dpx, dpy, _, _ = _spectral_2d(
                X, Y, amp_scale=amp_p, seed=SPECTRAL_SEED + n + 22, dtype=dtype
            )
            u = u0 + jnp.stack([d0, d1], axis=-1)
            p = p0 + dp
            # Exact derivatives of perturbed field (δ_t = 0)
            u_t = base["u_t"].astype(dtype)
            g = base["u_grad"].astype(dtype)
            # g[..., i, j]
            u0x = g[..., 0, 0] + d0x
            u0y = g[..., 0, 1] + d0y
            u1x = g[..., 1, 0] + d1x
            u1y = g[..., 1, 1] + d1y
            lap0 = base["u_laplacian"].astype(dtype)[..., 0] + d0xx + d0yy
            lap1 = base["u_laplacian"].astype(dtype)[..., 1] + d1xx + d1yy
            px = base["p_grad"].astype(dtype)[..., 0] + dpx
            py = base["p_grad"].astype(dtype)[..., 1] + dpy
            adv = jnp.stack(
                [u[..., 0] * u0x + u[..., 1] * u0y, u[..., 0] * u1x + u[..., 1] * u1y],
                axis=-1,
            )
            rhs = u_t + adv + jnp.stack([px, py], axis=-1)
            lap = jnp.stack([lap0, lap1], axis=-1)
            # pointwise LSQ β then μ = β (rho=U=L=1)
            N = jnp.sum(rhs * lap, axis=-1)
            D = jnp.sum(lap * lap, axis=-1)
            nu_ref = N / (D + 1e-30)
            den_exact = jnp.linalg.norm(lap, axis=-1)
            exclude = True
        state = {
            "u": u,
            "u_t": u_t if family == "spectral" else base["u_t"].astype(dtype),
            "p": p,
            "x": x,
            "y": x,
        }
        if family == "noise":
            state["u_t"] = base["u_t"].astype(dtype)
        est = estimate_implied_error(
            state,
            {"rho": 1.0, "U": 1.0, "L": 1.0},
            law_name="momentum_navier_stokes",
            fd_order=4,
            periodic=True,
        )
        assert est is not None
        hx = float(x[1] - x[0])
        uu0 = state["u"][..., 0]
        uu1 = state["u"][..., 1]

        def _sd(a, ax, d):
            return strided_diff_uniform(
                a, hx, stride=1, deriv_order=d, fd_order=4, axis=ax, periodic=True
            )

        lap_fd = jnp.stack(
            [_sd(uu0, 0, 2) + _sd(uu0, 1, 2), _sd(uu1, 0, 2) + _sd(uu1, 1, 2)],
            axis=-1,
        )
        adv_fd = jnp.stack(
            [
                uu0 * _sd(uu0, 0, 1) + uu1 * _sd(uu0, 1, 1),
                uu0 * _sd(uu1, 0, 1) + uu1 * _sd(uu1, 1, 1),
            ],
            axis=-1,
        )
        pg = jnp.stack(
            [_sd(state["p"], 0, 1), _sd(state["p"], 1, 1)],
            axis=-1,
        )
        rhs_fd = state["u_t"] + adv_fd + pg
        beta = _project_scalar_coefficient(rhs_fd, lap_fd)
        thr, fit_thr, min_frac, min_count = _gate_params(
            {
                "implied_min_identifiable_count": 1,
                "implied_min_identifiable_fraction": 0.0,
            }
        )
        beta_m, _, meta = _apply_viscosity_conditioning(
            beta,
            rhs_fd,
            lap_fd,
            [state["u_t"], adv_fd, pg],
            term_threshold=thr,
            fit_threshold=fit_thr,
            min_frac=min_frac,
            min_count=min_count,
        )
        mask = meta.get("identifiable_mask", meta.get("identifiable", True))
        legacy = jnp.asarray(mask, dtype=bool) & jnp.isfinite(beta_m)
        den_fd = jnp.linalg.norm(lap_fd, axis=-1)
        metrics = _usable_and_metrics(
            value=est.value,
            y=est.error_half_width,
            reliability=est.reliability,
            legacy=legacy,
            nu_ref=nu_ref,
            den_exact=den_exact if family == "spectral" else den_fd,
            dtype=dtype,
            exclude_singular=exclude,
        )
        metrics["grid"] = n
        out.append(metrics)
        go.append(
            {
                "grid": n,
                "legacy": _go_nogo_counts(
                    value=est.value,
                    y=est.error_half_width,
                    reliability=est.reliability,
                    legacy_ident=legacy,
                    universe=_weak_universe(
                        est.value, den_exact if family == "spectral" else den_fd
                    ),
                    nu_ref=nu_ref,
                    den_ref=den_exact if family == "spectral" else den_fd,
                    dtype=dtype,
                    mode="legacy",
                ),
                "error_based": _go_nogo_counts(
                    value=est.value,
                    y=est.error_half_width,
                    reliability=est.reliability,
                    legacy_ident=legacy,
                    universe=_weak_universe(
                        est.value, den_exact if family == "spectral" else den_fd
                    ),
                    nu_ref=nu_ref,
                    den_ref=den_exact if family == "spectral" else den_fd,
                    dtype=dtype,
                    mode="error_based",
                ),
            }
        )
    return out, go


def _assert_realistic(metrics_list, *, dtype, fixture: str):
    cov_min = 0.90 if dtype == jnp.float64 else 0.80
    failures = []
    for i, m in enumerate(metrics_list):
        if not (m["coverage"] >= cov_min - 1e-12):
            failures.append(
                f"{fixture} grid[{i}] coverage {m['coverage']} < {cov_min}"
            )
    fine = metrics_list[-1]
    if not (fine["usable_frac"] >= 0.80 - 1e-12):
        failures.append(
            f"{fixture} finest usable_frac {fine['usable_frac']} < 0.80"
        )
    if fine["n_clean_elig"] > 0 and not (
        fine["sharpness_clean"] <= 10.0 + 1e-12
    ):
        failures.append(
            f"{fixture} finest sharpness_clean {fine['sharpness_clean']} > 10"
        )
    if fine["n_inflated_elig"] > 0 and not (
        fine["sharpness_inflated"] <= 30.0 + 1e-12
    ):
        failures.append(
            f"{fixture} finest sharpness_inflated {fine['sharpness_inflated']} > 30"
        )
    return failures


@pytest.mark.parametrize(
    "fixture,family,dtype_name",
    [
        ("burgers", "noise", "f64"),
        ("burgers", "noise", "f32"),
        ("burgers", "spectral", "f64"),
        ("burgers", "spectral", "f32"),
        ("fourier", "noise", "f64"),
        ("fourier", "noise", "f32"),
        ("fourier", "spectral", "f64"),
        ("fourier", "spectral", "f32"),
        ("tg", "noise", "f64"),
        ("tg", "noise", "f32"),
        ("tg", "spectral", "f64"),
        ("tg", "spectral", "f32"),
    ],
)
def test_section1b_realistic_fixtures(fixture, family, dtype_name):
    dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
    if fixture == "burgers":
        grids = BURGERS_F64 if dtype_name == "f64" else BURGERS_F32
        metrics, _ = _run_burgers_realistic(grids, dtype, family=family)
    elif fixture == "fourier":
        grids = FOURIER_F64 if dtype_name == "f64" else FOURIER_F32
        alpha = FOURIER_ALPHA_F64 if dtype_name == "f64" else FOURIER_ALPHA_F32
        metrics, _ = _run_fourier_realistic(grids, dtype, alpha, family=family)
    else:
        ns = TG_F64 if dtype_name == "f64" else TG_F32
        metrics, _ = _run_tg_realistic(ns, dtype, family=family)
    name = f"{fixture}_{family}_{dtype_name}"
    failures = _assert_realistic(metrics, dtype=dtype, fixture=name)
    # Always print metrics for the PR report path
    print(f"\n=== {name} ===")
    for m in metrics:
        print(
            {
                k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in m.items()
            }
        )
    assert not failures, "; ".join(failures)


def test_section1b_go_nogo_comparison():
    """Pre-registered go/no-go on finest realistic grids; asserts decision table."""
    cells = []
    # Burgers
    for family in ("noise", "spectral"):
        for dtype_name, grids in (("f64", BURGERS_F64), ("f32", BURGERS_F32)):
            dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
            _, go = _run_burgers_realistic(grids, dtype, family=family)
            cells.append(("burgers", family, dtype_name, go[-1]))
    # Fourier
    for family in ("noise", "spectral"):
        for dtype_name, grids, alpha in (
            ("f64", FOURIER_F64, FOURIER_ALPHA_F64),
            ("f32", FOURIER_F32, FOURIER_ALPHA_F32),
        ):
            dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
            _, go = _run_fourier_realistic(grids, dtype, alpha, family=family)
            cells.append(("fourier", family, dtype_name, go[-1]))
    # TG
    for family in ("noise", "spectral"):
        for dtype_name, ns in (("f64", TG_F64), ("f32", TG_F32)):
            dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
            _, go = _run_tg_realistic(ns, dtype, family=family)
            cells.append(("tg", family, dtype_name, go[-1]))

    all_pass = True
    rows = []
    for fixture, family, dtype_name, cell in cells:
        leg = cell["legacy"]
        err = cell["error_based"]
        ok_a = err["a"] >= leg["a"] - 1e-15
        ok_b = (err["b"] <= leg["b"] + 1e-15) if (
            np.isfinite(err["b"]) and np.isfinite(leg["b"])
        ) else (not np.isfinite(leg["b"]) or np.isfinite(err["b"]))
        # If legacy has no ident points, b is nan — treat error-based nan as equal
        if not np.isfinite(leg["b"]) and not np.isfinite(err["b"]):
            ok_b = True
        elif not np.isfinite(leg["b"]) and np.isfinite(err["b"]):
            ok_b = True  # error-based produced a finite median; not worse
        elif np.isfinite(leg["b"]) and not np.isfinite(err["b"]):
            ok_b = False
        ok_c = err["c"] <= leg["c"]
        cell_ok = ok_a and ok_b and ok_c
        all_pass = all_pass and cell_ok
        row = {
            "fixture": fixture,
            "family": family,
            "dtype": dtype_name,
            "legacy": leg,
            "error_based": err,
            "ok_a": ok_a,
            "ok_b": ok_b,
            "ok_c": ok_c,
            "cell_ok": cell_ok,
        }
        rows.append(row)
        print(row)

    decision = "SHIP_PR_B" if all_pass else "DROP_PR_B"
    print("GO_NOGO_DECISION", decision)
    # Persist for the design note / PR body
    out_path = Path("docs/design/2.6.0-pr-a2-results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"decision": decision, "rows": rows}
    # jsonify
    def _conv(o):
        if isinstance(o, dict):
            return {k: _conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_conv(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        return o

    out_path.write_text(json.dumps(_conv(payload), indent=2))
    # Do not assert all_pass — decision is the result; surface in PR.
    assert decision in ("SHIP_PR_B", "DROP_PR_B")


def test_section1b_held_out_case_study_report():
    """Report-only held-out Burgers case study (no pass/fail)."""
    path = Path(
        "docs/case-studies/function-space-certification-v2/results/burgers_implied.json"
    )
    data = json.loads(path.read_text())
    rows = []
    for g in data["grids"]:
        nx, nt = int(g["nx"]), int(g["nt"])
        x_full = jnp.asarray(g["x"], dtype=jnp.float64)
        t_full = jnp.asarray(g["t"], dtype=jnp.float64)
        u_mid = jnp.asarray(g["u_mid"], dtype=jnp.float64)
        # Match stored subsample policy from PR A note
        if u_mid.shape == (nt, nx):
            x, t, u = x_full, t_full, u_mid
        elif nx == 256 and nt == 128 and u_mid.shape == (128, 128):
            x = x_full[::2]
            t = t_full  # ::1
            u = u_mid
        elif nx == 1024 and nt == 256 and u_mid.shape == (128, 128):
            x = x_full[::8]
            t = t_full[::2]
            u = u_mid
        else:
            # generic: trim coords to u_mid shape
            t = t_full[: u_mid.shape[0]]
            x = x_full[: u_mid.shape[1]]
            u = u_mid
        # cert midpoint
        lo = jnp.asarray(g["nu_cert_lower"], dtype=jnp.float64)
        hi = jnp.asarray(g["nu_cert_upper"], dtype=jnp.float64)
        # may be subsampled similarly
        if lo.shape != u.shape:
            lo = lo[: u.shape[0], : u.shape[1]] if lo.ndim == 2 else lo
            hi = hi[: u.shape[0], : u.shape[1]] if hi.ndim == 2 else hi
        mid = 0.5 * (lo + hi)
        state = {"u": u[..., None] if u.ndim == 2 else u, "x": x, "t": t}
        if state["u"].ndim == 2:
            state["u"] = state["u"][..., None]
        est = estimate_implied_error(
            state, {}, law_name="burgers_equation", fd_order=4, periodic=True
        )
        assert est is not None
        rel = jnp.asarray(est.reliability)
        y = jnp.asarray(est.error_half_width)
        val = jnp.asarray(est.value)
        n = rel.size
        frac = {
            "clean": float(jnp.mean(rel == RELIABILITY_CLEAN)),
            "inflated": float(jnp.mean(rel == RELIABILITY_INFLATED)),
            "unreliable": float(jnp.mean(rel == RELIABILITY_UNRELIABLE)),
        }
        usable = (rel == RELIABILITY_CLEAN) | (rel == RELIABILITY_INFLATED)
        m = usable & jnp.isfinite(y) & jnp.isfinite(val) & jnp.isfinite(mid)
        if int(jnp.sum(m)) == 0:
            cov = float("nan")
        else:
            cov = float(jnp.mean(jnp.abs(val[m] - mid[m]) <= y[m]))
        tau = 1e-15

        def _sharp(code):
            mm = m & (rel == code)
            if int(jnp.sum(mm)) == 0:
                return float("nan")
            return float(
                jnp.median(y[mm] / jnp.maximum(jnp.abs(val[mm] - mid[mm]), tau))
            )

        wide = jnp.isfinite(y) & jnp.isfinite(val) & (
            y / jnp.maximum(jnp.abs(val), tau) > 0.5
        )
        wide_frac = float(jnp.mean(wide)) if n else float("nan")
        warn = wide_frac > 0.25
        row = {
            "nx": nx,
            "nt": nt,
            "stored_shape": list(u.shape),
            "frac": frac,
            "coverage_mid_clean_inflated": cov,
            "sharpness_clean": _sharp(RELIABILITY_CLEAN),
            "sharpness_inflated": _sharp(RELIABILITY_INFLATED),
            "wide_bar_frac": wide_frac,
            "coarse_grid_warning": warn,
        }
        rows.append(row)
        print(row)

    out_path = Path("docs/design/2.6.0-pr-a2-case-study-note.md")
    lines = [
        "# 2.6.0 PR A2 — Burgers case-study note (report-only)",
        "",
        "**Status:** held-out documented check for §1b. Not CI-gated; no pass/fail.",
        "",
        "Same stored-field / subsample policy as `2.6.0-pr-a-case-study-note.md`.",
        "Reliability is graded (clean / inflated / unreliable); coverage uses clean∪inflated",
        "against the certified midpoint.",
        "",
        "| Grid | clean | inflated | unreliable | Coverage (clean∪inflated) | Sharp clean | Sharp inflated | Wide-bar frac | Coarse warn? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['nx']}×{r['nt']} | {r['frac']['clean']:.3f} | {r['frac']['inflated']:.3f} | "
            f"{r['frac']['unreliable']:.3f} | {r['coverage_mid_clean_inflated']} | "
            f"{r['sharpness_clean']} | {r['sharpness_inflated']} | {r['wide_bar_frac']:.3f} | "
            f"{'yes' if r['coarse_grid_warning'] else 'no'} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n")
    assert len(rows) == 4
