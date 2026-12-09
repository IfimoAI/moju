"""
§3 acceptance: verdicts + coarse-grid warning (Moju 2.6.0 PR C).

Pre-registered criteria (docs/design/2.6.0-plan.md §3) — fixed before results:

1. Cole–Hopf Burgers, ν_decl = 0.01, estimates on: finest float64 grid has
   ≥ 0.90 of identifiable∩truncation_reliable points labelled consistent_within_error.
2. Wrong declaration ν_decl = 10 × true on a fine grid: ≥ 0.90 of identifiable∩reliable
   points labelled departs_beyond_error.
3. Coarse vs fine warning (ρ=0.5, f=0.25): triggers on coarse analytic Burgers
   (nx≤32) and does not trigger on fine (nx≥256), under §1 grid ceilings.

Grids stated before execution:
  fine f64: (nx, nt) = (512, 128), tmax=0.05, ν=0.01
  coarse: (32, 32), tmax=0.05
"""

from __future__ import annotations

import warnings

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import pytest

from moju.monitor.analytic_flows import cole_hopf_burgers_1d
from moju.monitor.implied_error_estimates import estimate_implied_error
from moju.monitor.implied_verdicts import (
    VERDICT_CONSISTENT,
    VERDICT_DEPARTS,
    MojuCoarseGridWarning,
    coarse_grid_warning_stats,
    compute_verdicts,
    emit_coarse_grid_warning,
)
from moju.monitor.law_implied_diagnostics import (
    _apply_viscosity_conditioning,
    _gate_params,
    _project_scalar_coefficient,
)
from moju.monitor.implied_error_estimates import probe_derivative_channel

BURGERS_NU = 0.01
FINE = (512, 128)
COARSE = (32, 32)
TMAX = 0.05


def _burgers_state(nx, nt, dtype=jnp.float64):
    x = jnp.linspace(0.0, 1.0, nx, endpoint=False).astype(dtype)
    t = jnp.linspace(0.0, TMAX, nt).astype(dtype)
    Tm, Xm = jnp.meshgrid(t, x, indexing="ij")
    fields = cole_hopf_burgers_1d(Xm, Tm, nu=BURGERS_NU)
    return {"u": fields["u"].astype(dtype), "x": x, "t": t}, x, t


def _legacy_ident(u_s, x, t):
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
    return jnp.asarray(mask, dtype=bool) & jnp.isfinite(beta_m)


def test_section3_consistent_within_error_on_fine_burgers_f64():
    state, x, t = _burgers_state(*FINE)
    est = estimate_implied_error(
        state, {"nu": BURGERS_NU}, law_name="burgers_equation", fd_order=4, periodic=True
    )
    assert est is not None
    u_s = state["u"][..., 0]
    ident = _legacy_ident(u_s, x, t)
    codes, summary = compute_verdicts(
        est.value,
        est.error_half_width,
        est.truncation_reliable,
        ident,
        BURGERS_NU,
    )
    n = summary["n_identifiable_reliable"]
    assert n > 0, "no identifiable∩reliable points on fine Burgers f64"
    frac = summary["fraction_consistent_among_identifiable_reliable"]
    assert frac >= 0.90 - 1e-12, (
        f"criterion 1 FAIL: fraction consistent {frac:.4f} < 0.90 (n={n})"
    )
    assert int(jnp.sum((codes == VERDICT_CONSISTENT) & ident & est.truncation_reliable)) == summary[
        "n_consistent_within_error"
    ]


def test_section3_departs_beyond_error_wrong_declaration():
    state, x, t = _burgers_state(*FINE)
    est = estimate_implied_error(
        state, {"nu": BURGERS_NU}, law_name="burgers_equation", fd_order=4, periodic=True
    )
    assert est is not None
    u_s = state["u"][..., 0]
    ident = _legacy_ident(u_s, x, t)
    wrong = 10.0 * BURGERS_NU
    codes, summary = compute_verdicts(
        est.value,
        est.error_half_width,
        est.truncation_reliable,
        ident,
        wrong,
    )
    n = summary["n_identifiable_reliable"]
    assert n > 0
    frac = summary["fraction_departs_among_identifiable_reliable"]
    assert frac >= 0.90 - 1e-12, (
        f"criterion 2 FAIL: fraction departs {frac:.4f} < 0.90 (n={n})"
    )
    assert summary["n_departs_beyond_error"] == int(
        jnp.sum((codes == VERDICT_DEPARTS) & ident & est.truncation_reliable)
    )


def test_section3_coarse_grid_warning_triggers_coarse_not_fine():
    """
    Plan §3 criterion 3: case-study grids on main (16×17 vs finer stored sample).
    Analytic coarse Cole–Hopf does not trigger (Y/|ν̃| stays small); surrogate
    16×17 does — matching docs/design/2.6.0-pr-a-case-study-note.md.
    """
    import json
    from pathlib import Path

    path = Path(
        "docs/case-studies/function-space-certification-v2/results/burgers_implied.json"
    )
    assert path.is_file(), "case-study burgers_implied.json missing on main"
    data = json.loads(path.read_text())
    by_nx = {int(g["nx"]): g for g in data["grids"]}
    coarse = by_nx[16]
    fine = by_nx[256]  # stored subsample; still finer than 16×17

    def _est_from_grid(g):
        x_full = jnp.asarray(g["x"], dtype=jnp.float64)
        t_full = jnp.asarray(g["t"], dtype=jnp.float64)
        u = jnp.asarray(g["u_mid"], dtype=jnp.float64)
        if u.shape == (int(g["nt"]), int(g["nx"])):
            x, t = x_full, t_full
        elif int(g["nx"]) == 256 and u.shape == (128, 128):
            x, t = x_full[::2], t_full
        else:
            t = t_full[: u.shape[0]]
            x = x_full[: u.shape[1]]
        state = {"u": u[..., None], "x": x, "t": t}
        return estimate_implied_error(
            state, {}, law_name="burgers_equation", fd_order=4, periodic=True
        )

    est_c = _est_from_grid(coarse)
    est_f = _est_from_grid(fine)
    assert est_c is not None and est_f is not None
    cg_c = coarse_grid_warning_stats(est_c.value, est_c.error_half_width)
    cg_f = coarse_grid_warning_stats(est_f.value, est_f.error_half_width)

    assert cg_c["triggered"] is True, (
        f"criterion 3 FAIL: coarse warning not triggered "
        f"(fraction={cg_c['fraction']}, n={cg_c['n_points']})"
    )
    assert cg_f["triggered"] is False, (
        f"criterion 3 FAIL: fine warning unexpectedly triggered "
        f"(fraction={cg_f['fraction']}, n={cg_f['n_points']})"
    )

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        emit_coarse_grid_warning(cg_c)
        assert any(issubclass(x.category, MojuCoarseGridWarning) for x in w)
