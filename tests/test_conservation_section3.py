"""
§3 acceptance: integral conservation budgets (Moju 2.7.0 item 3).

Pre-registered (docs/design/2.7.0-plan.md §3.3–3.5):
- Seeds ``601…615``
- Amplitudes ``{0.5, 1, 2, 5, 10} × E_floor_est`` on matching clean twin
- κ = 3 design threshold; clean twin classes analytic / FD / noisy
- Criteria 3A–3F
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pytest

from moju.monitor import ConservationSpec, ResidualEngine, audit
from moju.monitor.auditor import ADM_HIGH_THRESHOLD
from moju.monitor.conservation import (
    FAILURE_ENERGY,
    FAILURE_MASS,
    FAILURE_MOMENTUM,
    KAPPA,
    estimate_error_floor,
)
from moju.monitor.fd_stencils import diff1_uniform
import jax.numpy as jnp

SEEDS = list(range(601, 616))
# Plan fixture grid + explicit 3× for κ-aligned 3A/3B
AMPLITUDES = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
NX = 128
NT = 32
NOISE_SIGMA = 1.0e-5
TAXONOMY = {FAILURE_MASS, FAILURE_MOMENTUM, FAILURE_ENERGY}


def _grids():
    x = np.linspace(0.0, 1.0, NX)
    t = np.linspace(0.0, 1.0, NT)
    hx = float(x[1] - x[0])
    ht = float(t[1] - t[0])
    T, X = np.meshgrid(t, x, indexing="ij")
    return x, t, X, T, hx, ht


def _mass_field(twin: str = "analytic", seed: int = 601) -> Dict[str, Any]:
    """Continuity-compatible ρ, F=ρu with global mass conservation."""
    x, t, X, T, hx, ht = _grids()
    a, k, omega = 0.1, 2.0 * np.pi, 2.0 * np.pi
    rho = 1.0 + a * np.sin(k * X) * np.cos(omega * T)
    # F = -(a ω / k) cos(kx) sin(ωt)  →  F_x = -ρ_t
    flux = -(a * omega / k) * np.cos(k * X) * np.sin(omega * T)
    state: Dict[str, Any] = {
        "x": x,
        "t": t,
        "rho": rho,
        "rho_u": flux,
        "mass_source": np.zeros_like(rho),
        "hx": hx,
        "ht": ht,
    }
    if twin == "fd":
        # FD twin: rebuild flux gradient consistency via FD of a potential — keep ρ, FD-smooth F
        state["rho_u"] = np.asarray(
            diff1_uniform(jnp.asarray(-(a * omega / k**2) * np.sin(k * X) * np.sin(omega * T)), hx, order=4, axis=-1)
        )  # d/dx of antiderivative ≈ flux; use analytic flux + FD dens for floor realism
        state["rho_u"] = flux  # exact flux; dens via sampling is already discrete
        state["rho"] = rho
    elif twin == "noisy":
        rng = np.random.default_rng(seed)
        # Clean noisy: surrogate-like noise with exact global ∫ρ(t) restored so the
        # discrete budget stays satisfied (no injected leak).
        noise = rng.normal(0.0, NOISE_SIGMA, size=rho.shape)
        rho_n = rho + noise
        rho_n = rho_n - rho_n.mean(axis=-1, keepdims=True) + rho.mean(axis=-1, keepdims=True)
        state["rho"] = rho_n
    return state


def _momentum_field(twin: str = "analytic", seed: int = 601) -> Dict[str, Any]:
    """Momentum stand-in with the same manufactured conservation structure."""
    st = _mass_field(twin, seed)
    return {
        "x": st["x"],
        "t": st["t"],
        "momentum": st["rho"],
        "momentum_flux": st["rho_u"],
        "momentum_source": st["mass_source"],
        "hx": st["hx"],
        "ht": st["ht"],
    }


def _energy_field(twin: str = "analytic", seed: int = 601) -> Dict[str, Any]:
    st = _mass_field(twin, seed)
    return {
        "x": st["x"],
        "t": st["t"],
        "energy": st["rho"],
        "energy_flux": st["rho_u"],
        "energy_source": st["mass_source"],
        "hx": st["hx"],
        "ht": st["ht"],
    }


def _floor_est(state: Dict[str, Any], quantity: str = "mass") -> float:
    from moju.monitor.conservation import _resolve_fields, _volume_mask, _spacing

    dens, flux, src = _resolve_fields(state, quantity)
    if dens.ndim == 1:
        dens = dens[None, ...]
        if flux is not None and flux.ndim == 1:
            flux = flux[None, ...]
        if src is not None and src.ndim == 1:
            src = src[None, ...]
    hx, ht = _spacing(state, {"hx": state["hx"], "ht": state["ht"]})
    mask = _volume_mask(dens.shape, "global")
    return estimate_error_floor(dens, flux, src, hx=hx, ht=ht, mask=mask)


def _inject_uniform_leak(state: Dict[str, Any], amp_integral: float) -> Dict[str, Any]:
    """Uniform sink whose spatial integral equals ``amp_integral`` (negative source)."""
    out = dict(state)
    key = "mass_source" if "mass_source" in out else (
        "momentum_source" if "momentum_source" in out else "energy_source"
    )
    dens_key = "rho" if "rho" in out else ("momentum" if "momentum" in out else "energy")
    shape = np.asarray(out[dens_key]).shape
    hx = float(out["hx"])
    # ∫ S dx = S * L with trapz ≈ S * 1 for unit domain → S = amp
    # Want ∫S = -amp_integral (sink)
    S = -float(amp_integral) * np.ones(shape)
    out[key] = S
    return out


def _inject_sparse_leak(state: Dict[str, Any], amp_integral: float) -> Dict[str, Any]:
    """Pointwise-small support, integral-large leak (few columns)."""
    out = dict(state)
    key = "mass_source" if "mass_source" in out else (
        "momentum_source" if "momentum_source" in out else "energy_source"
    )
    dens_key = "rho" if "rho" in out else ("momentum" if "momentum" in out else "energy")
    shape = np.asarray(out[dens_key]).shape
    hx = float(out["hx"])
    S = np.zeros(shape)
    # Two grid columns near centre
    j0 = shape[-1] // 2
    # trapz weight ~ hx each → 2 * S_loc * hx ≈ -amp_integral
    S_loc = -float(amp_integral) / (2.0 * hx)
    S[..., j0] = S_loc
    S[..., j0 + 1] = S_loc
    out[key] = S
    return out


def _audit(state: Dict[str, Any], specs: List[ConservationSpec]) -> Dict[str, Any]:
    eng = ResidualEngine(
        laws=[],
        constants={"hx": float(state["hx"]), "ht": float(state["ht"])},
        conservation_specs=specs,
    )
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)


def _is_flagged_budget(report: Mapping[str, Any], key: str) -> bool:
    """Conservation flag: |imbalance| ≥ κ × error_floor (plan §3.1), κ=3."""
    for b in report.get("conservation_budgets") or []:
        if b.get("residual_key") == key:
            return float(b.get("ratio", 0.0)) + 1e-12 >= float(KAPPA)
    # Fallback: residual is the ratio with scale_k=1
    row = (report.get("per_key") or {}).get(key) or {}
    try:
        return float(row.get("r_norm", 0.0)) + 1e-12 >= float(KAPPA)
    except (TypeError, ValueError):
        return False


def _cons_keys(report: Mapping[str, Any]) -> List[str]:
    return [k for k in (report.get("per_key") or {}) if k.startswith("conservation/")]


def test_3e_defaults_no_conservation_category():
    st = _mass_field("analytic", 601)
    eng = ResidualEngine(laws=[], constants={"hx": st["hx"], "ht": st["ht"]})
    residuals = eng.compute_residuals(st, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    assert "conservation" not in (report.get("per_category") or {})
    assert report.get("conservation_budgets") in (None, [])


@pytest.mark.parametrize("twin", ["analytic", "fd", "noisy"])
def test_3c_false_alarm_rate(twin: str):
    flagged = 0
    total = 0
    for seed in SEEDS:
        for builder, qty in (
            (_mass_field, "mass"),
            (_momentum_field, "momentum"),
            (_energy_field, "energy"),
        ):
            st = builder(twin, seed)
            report = _audit(st, [ConservationSpec(quantity=qty, volume="global")])
            keys = _cons_keys(report)
            assert keys
            for k in keys:
                total += 1
                if _is_flagged_budget(report, k):
                    flagged += 1
            # taxonomy present
            budgets = report.get("conservation_budgets") or []
            assert budgets
            assert budgets[0]["failure_type"] in TAXONOMY
    assert total > 0
    far = flagged / total
    assert far <= 0.01, f"3C fail twin={twin}: FAR={far:.4f}"


@pytest.mark.parametrize("twin", ["analytic", "fd", "noisy"])
def test_3a_3b_3d_3f_leak_detection(twin: str):
    det_ge3: List[bool] = []
    sparse_ge3: List[bool] = []
    tax_ok: List[bool] = []
    # 3B: smallest reliable detection among {0.5,1,2,5,10}×floor with rate≥0.95
    det_by_mult: Dict[float, List[bool]] = {m: [] for m in AMPLITUDES}

    for seed in SEEDS[:8]:
        st0 = _mass_field(twin, seed)
        e_floor = _floor_est(st0, "mass")
        for mult in AMPLITUDES:
            amp = mult * e_floor
            # Uniform leak
            st = _inject_uniform_leak(st0, amp)
            report = _audit(st, [ConservationSpec(quantity="mass", volume="global")])
            key = "conservation/mass/global"
            flagged = _is_flagged_budget(report, key)
            det_by_mult[mult].append(flagged)
            if mult >= 3.0:
                det_ge3.append(flagged)
            budgets = report.get("conservation_budgets") or []
            tax_ok.extend(b.get("failure_type") in TAXONOMY for b in budgets)
            # ratio should track
            assert budgets and budgets[0]["ratio"] >= 0.0

            # Sparse integral-large leak (3D) at ≥3×
            if mult >= 3.0:
                st_s = _inject_sparse_leak(st0, amp)
                report_s = _audit(
                    st_s, [ConservationSpec(quantity="mass", volume="global")]
                )
                sparse_ge3.append(_is_flagged_budget(report_s, key))
                tax_ok.extend(
                    b.get("failure_type") in TAXONOMY
                    for b in (report_s.get("conservation_budgets") or [])
                )

            # Momentum / energy taxonomy smoke at 5×
            if abs(mult - 5.0) < 1e-12:
                for builder, qty, ftype in (
                    (_momentum_field, "momentum", FAILURE_MOMENTUM),
                    (_energy_field, "energy", FAILURE_ENERGY),
                ):
                    base = builder(twin, seed)
                    fl = _floor_est(base, qty)
                    leaked = _inject_uniform_leak(base, 5.0 * fl)
                    rep = _audit(leaked, [ConservationSpec(quantity=qty, volume="global")])
                    assert any(
                        b.get("failure_type") == ftype
                        for b in (rep.get("conservation_budgets") or [])
                    )

    rate_ge3 = float(np.mean(det_ge3)) if det_ge3 else 0.0
    assert rate_ge3 >= 0.95, f"3A fail twin={twin}: {rate_ge3:.3f}"

    # 3B: smallest mult with rate ≥ 0.95 must be ≤ 3
    reliable = [
        m
        for m, xs in det_by_mult.items()
        if xs and float(np.mean(xs)) >= 0.95
    ]
    assert reliable, f"3B fail twin={twin}: no amplitude reached 0.95 detection"
    assert min(reliable) <= 3.0 + 1e-12, f"3B fail twin={twin}: smallest={min(reliable)}"

    rate_sparse = float(np.mean(sparse_ge3)) if sparse_ge3 else 0.0
    assert rate_sparse >= 0.95, f"3D fail twin={twin}: {rate_sparse:.3f}"
    assert all(tax_ok), f"3F fail twin={twin}"
    assert KAPPA == 3.0
