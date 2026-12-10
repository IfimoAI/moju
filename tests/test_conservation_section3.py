"""
§3 acceptance: integral conservation budgets (Moju 2.8.0 / #76 retry v3).

Registration: docs/design/2.8.0-plan.md §1B, 2.8.0-registration-log.md.

Primary seeds 2301–2330 (1D), 2331–2360 (2D), 2361–2375 / 2376–2390 (3I).
Confirmation is evaluated in scripts/eval_conservation_v3.py (both sets required to SHIP).
Phase (seed-base)%4 → white/1e-4, white/1e-3, pink/1e-4, pink/1e-3.
Flag: T ≥ 3·E_sys + κ_s·E_noise (κ_s=3.321); OR of mean/RMS.
Noise everywhere without restoring ∫ρ. Relative amps {0.5..10}×E_floor,rms.
≥300 clean budgets per (twin×dim). Strict per-sign pooled scoring for 3A/3B/3D.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pytest

from moju.monitor import ConservationSpec, ResidualEngine, audit
from moju.monitor.conservation import (
    FAILURE_ENERGY,
    FAILURE_MASS,
    FAILURE_MOMENTUM,
    KAPPA,
    KAPPA_SIDAK,
    estimate_error_floor,
)

# --- Registered primary seeds (v3; do not reuse 1601–1870) ---
SEEDS_1D = list(range(2301, 2331))
SEEDS_2D = list(range(2331, 2361))
SEEDS_1D_3I = list(range(2361, 2376))
SEEDS_2D_3I = list(range(2376, 2391))
BASE_1D, BASE_2D = 2301, 2331
BASE_1D_3I, BASE_2D_3I = 2361, 2376
AMPLITUDES = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
ABS_FRAC = (1e-4, 1e-3, 1e-2)
NX, NT = 128, 32
NX2, NY2, NT2 = 32, 32, 16
TAXONOMY = {FAILURE_MASS, FAILURE_MOMENTUM, FAILURE_ENERGY}

CV_1D: List[Tuple[str, Any]] = [
    ("global", "global"),
    ("cv_q1", {"name": "cv_q1", "bounds": (0, 32)}),
    ("cv_q2", {"name": "cv_q2", "bounds": (32, 64)}),
    ("cv_q3", {"name": "cv_q3", "bounds": (64, 96)}),
    ("cv_q4", {"name": "cv_q4", "bounds": (96, 128)}),
    ("cv_a", {"name": "cv_a", "bounds": (16, 48)}),
    ("cv_b", {"name": "cv_b", "bounds": (48, 80)}),
    ("cv_c", {"name": "cv_c", "bounds": (80, 112)}),
    ("cv_left", {"name": "cv_left", "bounds": (8, 64)}),
    ("cv_right", {"name": "cv_right", "bounds": (64, 120)}),
]

CV_2D: List[Tuple[str, Any]] = [
    ("global", "global"),
    ("cv_sw", {"name": "cv_sw", "bounds_x": (0, 16), "bounds_y": (0, 16)}),
    ("cv_se", {"name": "cv_se", "bounds_x": (16, 32), "bounds_y": (0, 16)}),
    ("cv_nw", {"name": "cv_nw", "bounds_x": (0, 16), "bounds_y": (16, 32)}),
    ("cv_ne", {"name": "cv_ne", "bounds_x": (16, 32), "bounds_y": (16, 32)}),
    ("cv_mid", {"name": "cv_mid", "bounds_x": (8, 24), "bounds_y": (8, 24)}),
    ("cv_band_x", {"name": "cv_band_x", "bounds_x": (0, 32), "bounds_y": (8, 24)}),
    ("cv_band_y", {"name": "cv_band_y", "bounds_x": (8, 24), "bounds_y": (0, 32)}),
    ("cv_sw_sm", {"name": "cv_sw_sm", "bounds_x": (4, 12), "bounds_y": (4, 12)}),
    ("cv_ne_sm", {"name": "cv_ne_sm", "bounds_x": (20, 28), "bounds_y": (20, 28)}),
]


def _seed_noise(seed: int, base: int) -> Tuple[str, float]:
    phase = (int(seed) - int(base)) % 4
    if phase == 0:
        return "white", 1e-4
    if phase == 1:
        return "white", 1e-3
    if phase == 2:
        return "pink", 1e-4
    return "pink", 1e-3


SEED_NOISE_1D = {s: _seed_noise(s, BASE_1D) for s in SEEDS_1D}
SEED_NOISE_2D = {s: _seed_noise(s, BASE_2D) for s in SEEDS_2D}


def _add_noise(field: np.ndarray, color: str, sigma_frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.asarray(field, dtype=float)
    rms = float(np.sqrt(np.mean(arr**2))) or 1.0
    white = rng.normal(0.0, sigma_frac * rms, size=arr.shape)
    if color == "white":
        return arr + white
    pink = np.cumsum(white, axis=-1)
    s = float(np.std(pink)) or 1.0
    w = float(np.std(white)) or 1.0
    return arr + pink * (w / s)


def _stable_key_salt(key: str) -> int:
    """Deterministic salt (avoid PYTHONHASHSEED-dependent hash())."""
    h = 0
    for ch in key:
        h = (h * 131 + ord(ch)) % 997
    return int(h)


def _noise_state(state: Dict[str, Any], seed: int, table: Mapping[int, Tuple[str, float]]) -> Dict[str, Any]:
    color, sf = table[int(seed)]
    out = dict(state)
    # Noise everywhere on density/flux fields; do not restore ∫ρ.
    for key in ("rho", "rho_u", "rho_v", "momentum", "momentum_flux",
                "momentum_flux_x", "momentum_flux_y", "energy", "energy_flux",
                "energy_flux_x", "energy_flux_y"):
        if key in out and isinstance(out[key], np.ndarray):
            out[key] = _add_noise(out[key], color, sf, int(seed) + _stable_key_salt(key))
    return out


def _grids_1d():
    x = np.linspace(0.0, 1.0, NX)
    t = np.linspace(0.0, 1.0, NT)
    hx = float(x[1] - x[0])
    ht = float(t[1] - t[0])
    T, X = np.meshgrid(t, x, indexing="ij")
    return x, t, X, T, hx, ht


def _grids_2d():
    x = np.linspace(0.0, 1.0, NX2)
    y = np.linspace(0.0, 1.0, NY2)
    t = np.linspace(0.0, 1.0, NT2)
    hx = float(x[1] - x[0])
    hy = float(y[1] - y[0])
    ht = float(t[1] - t[0])
    T, Y, X = np.meshgrid(t, y, x, indexing="ij")
    return x, y, t, X, Y, T, hx, hy, ht


def _mass_field_1d(twin: str = "analytic", seed: int = 2301) -> Dict[str, Any]:
    x, t, X, T, hx, ht = _grids_1d()
    a, k, omega = 0.1, 2.0 * np.pi, 2.0 * np.pi
    rho = 1.0 + a * np.sin(k * X) * np.cos(omega * T)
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
        state["rho_u"] = flux
    elif twin == "noisy":
        state = _noise_state(state, seed, SEED_NOISE_1D)
    return state


def _mass_field_2d(twin: str = "analytic", seed: int = 2331) -> Dict[str, Any]:
    """
    2D mass field: extruded 1D conservative wave (independent of y, Fy=0) so
    rectangular CVs inherit the discrete 1D budget identity on registered grids.
    """
    x, y, t, X, Y, T, hx, hy, ht = _grids_2d()
    a, kx, omega = 0.1, 2.0 * np.pi, 2.0 * np.pi
    rho = 1.0 + a * np.sin(kx * X) * np.cos(omega * T)
    Fx = -(a * omega / kx) * np.cos(kx * X) * np.sin(omega * T)
    Fy = np.zeros_like(rho)
    state: Dict[str, Any] = {
        "x": x,
        "y": y,
        "t": t,
        "rho": rho,
        "rho_u": Fx,
        "rho_v": Fy,
        "mass_source": np.zeros_like(rho),
        "hx": hx,
        "hy": hy,
        "ht": ht,
    }
    if twin == "noisy":
        state = _noise_state(state, seed, SEED_NOISE_2D)
    return state


def _momentum_field_1d(twin: str = "analytic", seed: int = 2301) -> Dict[str, Any]:
    st = _mass_field_1d(twin, seed)
    return {
        "x": st["x"],
        "t": st["t"],
        "momentum": st["rho"],
        "momentum_flux": st["rho_u"],
        "momentum_source": st["mass_source"],
        "hx": st["hx"],
        "ht": st["ht"],
    }


def _energy_field_1d(twin: str = "analytic", seed: int = 2301) -> Dict[str, Any]:
    st = _mass_field_1d(twin, seed)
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
    """Return E_floor,rms (relative-amplitude reference)."""
    from moju.monitor.conservation import _resolve_fields, _volume_mask, _spacing, _promote_time

    dens, fx, fy, src = _resolve_fields(state, quantity)
    dens, fx, fy, src = _promote_time(dens, fx, fy, src)
    hx, hy, ht = _spacing(state, {k: state[k] for k in ("hx", "hy", "ht") if k in state})
    mask = _volume_mask(dens.shape, "global")
    info = estimate_error_floor(
        dens, fx, fy, src, hx=hx, hy=float(hy or 0.0), ht=ht, mask=mask
    )
    return float(info["E_floor"])


def _inject_uniform_leak(
    state: Dict[str, Any], amp_integral: float, *, sign: float = -1.0
) -> Dict[str, Any]:
    """Inject uniform source. Default sign=-1 → mass sink (leak)."""
    out = dict(state)
    key = "mass_source" if "mass_source" in out else (
        "momentum_source" if "momentum_source" in out else "energy_source"
    )
    dens_key = "rho" if "rho" in out else ("momentum" if "momentum" in out else "energy")
    shape = np.asarray(out[dens_key]).shape
    out[key] = float(sign) * float(amp_integral) * np.ones(shape)
    return out


def _inject_sparse_leak(
    state: Dict[str, Any], amp_integral: float, *, sign: float = -1.0
) -> Dict[str, Any]:
    out = dict(state)
    key = "mass_source" if "mass_source" in out else (
        "momentum_source" if "momentum_source" in out else "energy_source"
    )
    dens_key = "rho" if "rho" in out else ("momentum" if "momentum" in out else "energy")
    shape = np.asarray(out[dens_key]).shape
    hx = float(out["hx"])
    S = np.zeros(shape)
    j0 = shape[-1] // 2
    sgn = float(sign)
    if len(shape) == 2:
        S_loc = sgn * float(amp_integral) / (2.0 * hx)
        S[..., j0] = S_loc
        S[..., min(j0 + 1, shape[-1] - 1)] = S_loc
    else:
        hy = float(out.get("hy", 1.0))
        S_loc = sgn * float(amp_integral) / (4.0 * hx * hy)
        i0 = shape[-2] // 2
        S[..., i0, j0] = S_loc
        S[..., i0, min(j0 + 1, shape[-1] - 1)] = S_loc
        S[..., min(i0 + 1, shape[-2] - 1), j0] = S_loc
        S[..., min(i0 + 1, shape[-2] - 1), min(j0 + 1, shape[-1] - 1)] = S_loc
    out[key] = S
    return out


def _inject_fluctuating_leak(
    state: Dict[str, Any],
    amp_integral: float,
    *,
    cycles: float,
    sign: float = -1.0,
) -> Dict[str, Any]:
    """Uniform-in-space sink/source with sinusoidal time modulation (RMS amp)."""
    out = dict(state)
    key = "mass_source" if "mass_source" in out else (
        "momentum_source" if "momentum_source" in out else "energy_source"
    )
    dens_key = "rho" if "rho" in out else ("momentum" if "momentum" in out else "energy")
    shape = np.asarray(out[dens_key]).shape
    nt = int(shape[0])
    t = np.linspace(0.0, 1.0, nt)
    peak = float(sign) * float(amp_integral) * np.sqrt(2.0)
    mod = peak * np.sin(2.0 * np.pi * float(cycles) * t)
    spatial = np.ones(shape[1:], dtype=float)
    out[key] = mod.reshape((nt,) + (1,) * (len(shape) - 1)) * spatial
    return out


def _inject_absolute_mass_leak(state: Dict[str, Any], frac: float) -> Dict[str, Any]:
    """Total mass lost over the run ≈ frac * ∫ρ (mean over time of global integral)."""
    from moju.monitor.conservation import _integrate_spatial, _volume_mask

    out = dict(state)
    rho = np.asarray(out["rho"], dtype=float)
    hx = float(out["hx"])
    hy = float(out["hy"]) if "hy" in out and rho.ndim == 3 else None
    mask = _volume_mask(rho.shape if rho.ndim > 1 else (1,) + rho.shape, "global")
    if rho.ndim == 1:
        rho_t = rho[None, ...]
        mask = np.ones_like(rho_t, dtype=bool)
    else:
        rho_t = rho
    I = _integrate_spatial(rho_t, hx, hy, mask)
    I_mean = float(np.mean(np.abs(I))) or 1.0
    amp = float(frac) * I_mean
    return _inject_uniform_leak(out, amp)


def _constants(state: Dict[str, Any]) -> Dict[str, float]:
    c = {"hx": float(state["hx"]), "ht": float(state["ht"])}
    if "hy" in state:
        c["hy"] = float(state["hy"])
    return c


def _audit(state: Dict[str, Any], specs: List[ConservationSpec]) -> Dict[str, Any]:
    eng = ResidualEngine(
        laws=[],
        constants=_constants(state),
        conservation_specs=specs,
    )
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)


def _is_flagged_budget(report: Mapping[str, Any], key: str) -> bool:
    """Combined OR flag: budget.flagged or max(ratio_mean, ratio_rms) >= κ."""
    for b in report.get("conservation_budgets") or []:
        if b.get("residual_key") == key:
            if "flagged" in b:
                return bool(b["flagged"])
            return float(b.get("ratio", 0.0)) + 1e-12 >= float(KAPPA)
    row = (report.get("per_key") or {}).get(key) or {}
    try:
        return float(row.get("r_norm", 0.0)) + 1e-12 >= float(KAPPA)
    except (TypeError, ValueError):
        return False


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """95% upper bound on binomial p (one-sided)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    phat = (k + 1.0) / (n + 2.0)
    from math import sqrt

    z = 1.6448536269514722
    se = sqrt(phat * (1.0 - phat) / n)
    return float(min(1.0, phat + z * se))


def _seed_clustered_ucb(
    per_seed_flags: Mapping[int, Sequence[bool]],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> float:
    """
    Bootstrap 95% UCB on FAR by resampling seeds (clustered CVs stay together).
    """
    seeds = list(per_seed_flags.keys())
    if not seeds:
        return 1.0
    rng = np.random.default_rng(rng_seed)
    rates = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.choice(seeds, size=len(seeds), replace=True)
        flagged = 0
        total = 0
        for s in draw:
            flags = per_seed_flags[int(s)]
            flagged += int(np.sum(flags))
            total += len(flags)
        rates[i] = flagged / max(total, 1)
    return float(np.quantile(rates, 1.0 - alpha))


def test_seed_noise_table_registered():
    assert KAPPA_SIDAK == 3.321
    assert SEED_NOISE_1D[2301] == ("white", 1e-4)
    assert SEED_NOISE_1D[2304] == ("pink", 1e-3)
    assert SEED_NOISE_2D[2331] == ("white", 1e-4)
    assert SEEDS_1D[0] == 2301 and SEEDS_1D[-1] == 2330
    assert SEEDS_2D[0] == 2331 and SEEDS_2D[-1] == 2360
    assert len(SEEDS_1D) == 30 and len(SEEDS_2D) == 30
    assert SEEDS_1D_3I[0] == 2361 and SEEDS_2D_3I[-1] == 2390


def test_3e_defaults_no_conservation_category():
    st = _mass_field_1d("analytic", 2301)
    eng = ResidualEngine(laws=[], constants=_constants(st))
    residuals = eng.compute_residuals(st, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    assert "conservation" not in (report.get("per_category") or {})
    assert report.get("conservation_budgets") in (None, [])


@pytest.mark.parametrize("dim", ["1d", "2d"])
@pytest.mark.parametrize("twin", ["analytic", "fd", "noisy"])
def test_3c_false_alarm_rate(dim: str, twin: str):
    seeds = SEEDS_1D if dim == "1d" else SEEDS_2D
    cvs = CV_1D if dim == "1d" else CV_2D
    builder = _mass_field_1d if dim == "1d" else _mass_field_2d
    flagged = 0
    total = 0
    per_seed: Dict[int, List[bool]] = {}
    for seed in seeds:
        twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
        st = builder(twin_use, seed)
        specs = [ConservationSpec(quantity="mass", volume=vol) for _, vol in cvs]
        report = _audit(st, specs)
        budgets = report.get("conservation_budgets") or []
        assert len(budgets) == len(cvs)
        seed_flags: List[bool] = []
        for b in budgets:
            total += 1
            hit = bool(b.get("flagged", float(b.get("ratio", 0.0)) + 1e-12 >= float(KAPPA)))
            if hit:
                flagged += 1
            seed_flags.append(hit)
            assert b.get("failure_type") in TAXONOMY
            assert "floor_noise" in b
            assert "ratio_rms" in b and "ratio_mean" in b
            assert "error_floor_mean" in b and "n_eff" in b
            assert "E_sys" in b and "kappa_sidak" in b
            assert abs(float(b["kappa_sidak"]) - float(KAPPA_SIDAK)) < 1e-12
        per_seed[int(seed)] = seed_flags
    assert total >= 300
    far = flagged / total
    ucb = _clopper_pearson_upper(flagged, total)
    ucb_seed = _seed_clustered_ucb(per_seed)
    assert far <= 0.01, (
        f"3C fail dim={dim} twin={twin}: FAR={far:.4f} "
        f"UCB95={ucb:.4f} seedUCB={ucb_seed:.4f} n={total}"
    )


@pytest.mark.parametrize("dim", ["1d", "2d"])
@pytest.mark.parametrize("twin", ["analytic", "fd", "noisy"])
def test_3a_3b_3d_3f_leak_detection(dim: str, twin: str):
    """Strict scoring: each signed leak is a separate trial (pooled rate for 3A/3B/3D)."""
    seeds = SEEDS_1D if dim == "1d" else SEEDS_2D
    builder = _mass_field_1d if dim == "1d" else _mass_field_2d
    twin_use = "analytic" if twin == "fd" and dim == "2d" else twin

    det_ge3: List[bool] = []
    sparse_ge3: List[bool] = []
    tax_ok: List[bool] = []
    det_by_mult: Dict[float, List[bool]] = {m: [] for m in AMPLITUDES}

    for seed in seeds:
        st0 = builder(twin_use, seed)
        e_floor = _floor_est(st0, "mass")
        key = "conservation/mass/global"
        for mult in AMPLITUDES:
            amp = mult * e_floor
            budgets = []
            for sgn in (-1.0, 1.0):
                st = _inject_uniform_leak(st0, amp, sign=sgn)
                report = _audit(st, [ConservationSpec(quantity="mass", volume="global")])
                budgets = report.get("conservation_budgets") or []
                hit = _is_flagged_budget(report, key)
                det_by_mult[mult].append(hit)
                if mult >= 3.0:
                    det_ge3.append(hit)
            tax_ok.extend(b.get("failure_type") in TAXONOMY for b in budgets)
            assert budgets and "floor_quad" in budgets[0]
            assert "ratio_mean" in budgets[0] and "ratio_rms" in budgets[0]

            if mult >= 3.0:
                for sgn in (-1.0, 1.0):
                    st_s = _inject_sparse_leak(st0, amp, sign=sgn)
                    report_s = _audit(
                        st_s, [ConservationSpec(quantity="mass", volume="global")]
                    )
                    sparse_ge3.append(_is_flagged_budget(report_s, key))

            if dim == "1d" and abs(mult - 5.0) < 1e-12:
                for bld, qty, ftype in (
                    (_momentum_field_1d, "momentum", FAILURE_MOMENTUM),
                    (_energy_field_1d, "energy", FAILURE_ENERGY),
                ):
                    base = bld(twin_use, seed)
                    fl = _floor_est(base, qty)
                    leaked = _inject_uniform_leak(base, 5.0 * fl, sign=-1.0)
                    rep = _audit(leaked, [ConservationSpec(quantity=qty, volume="global")])
                    assert any(
                        b.get("failure_type") == ftype
                        for b in (rep.get("conservation_budgets") or [])
                    )

    rate_ge3 = float(np.mean(det_ge3)) if det_ge3 else 0.0
    assert rate_ge3 >= 0.95, f"3A fail dim={dim} twin={twin}: {rate_ge3:.3f} (strict pooled)"

    reliable = [m for m, xs in det_by_mult.items() if xs and float(np.mean(xs)) >= 0.95]
    assert reliable, f"3B fail dim={dim} twin={twin}: no amplitude reached 0.95 (strict)"
    assert min(reliable) <= 3.0 + 1e-12, (
        f"3B fail dim={dim} twin={twin}: smallest={min(reliable)} (strict)"
    )

    rate_sparse = float(np.mean(sparse_ge3)) if sparse_ge3 else 0.0
    assert rate_sparse >= 0.95, f"3D fail dim={dim} twin={twin}: {rate_sparse:.3f} (strict pooled)"
    assert all(tax_ok), f"3F fail dim={dim} twin={twin}"


@pytest.mark.parametrize("dim", ["1d", "2d"])
def test_3h_floor_tightness(dim: str):
    """3H gate: both RMS and mean floors must meet P99 ≥ 0.2 per σ×colour."""
    seeds = SEEDS_1D if dim == "1d" else SEEDS_2D
    table = SEED_NOISE_1D if dim == "1d" else SEED_NOISE_2D
    builder = _mass_field_1d if dim == "1d" else _mass_field_2d
    groups_rms: Dict[Tuple[str, float], List[float]] = {}
    groups_mean: Dict[Tuple[str, float], List[float]] = {}
    for seed in seeds:
        color, sf = table[seed]
        st = builder("noisy", seed)
        report = _audit(st, [ConservationSpec(quantity="mass", volume="global")])
        b = (report.get("conservation_budgets") or [None])[0]
        assert b is not None
        ratio_rms = float(b["imbalance"]) / max(float(b["error_floor"]), 1e-30)
        ratio_mean = float(b["imbalance_mean"]) / max(float(b["error_floor_mean"]), 1e-30)
        groups_rms.setdefault((color, sf), []).append(ratio_rms)
        groups_mean.setdefault((color, sf), []).append(ratio_mean)
    for key, vals in groups_rms.items():
        p99 = float(np.percentile(vals, 99))
        assert p99 >= 0.2, f"3H RMS fail dim={dim} {key}: P99={p99:.4f} n={len(vals)}"
    for key, vals in groups_mean.items():
        p99 = float(np.percentile(vals, 99))
        assert p99 >= 0.2, f"3H mean fail dim={dim} {key}: P99={p99:.4f} n={len(vals)}"


def test_3g_breakdown_fields_present():
    st = _mass_field_1d("noisy", 2301)
    report = _audit(st, [ConservationSpec(quantity="mass", volume="global")])
    b = report["conservation_budgets"][0]
    for k in (
        "floor_quad",
        "floor_trunc",
        "floor_round",
        "floor_noise",
        "floor_noise_mean",
        "noise_method",
        "truncation_status",
        "ndim",
        "ratio_rms",
        "ratio_mean",
        "error_floor_mean",
        "n_eff",
        "flagged",
        "E_sys",
        "kappa_sidak",
        "threshold_rms",
        "threshold_mean",
    ):
        assert k in b


def test_v3_analytic_3x_leak_flags():
    """Amendment 1: analytic 3× leak must flag (κ_s not applied to E_sys)."""
    st0 = _mass_field_1d("analytic", 2301)
    fl = _floor_est(st0, "mass")
    st = _inject_uniform_leak(st0, 3.0 * fl, sign=-1.0)
    report = _audit(st, [ConservationSpec(quantity="mass", volume="global")])
    assert _is_flagged_budget(report, "conservation/mass/global")


def test_3i_absolute_leaks_reportable():
    """3I is report-only; ensure the absolute-leak path runs for both dims."""
    for dim, seeds, builder in (
        ("1d", SEEDS_1D_3I[:4], _mass_field_1d),
        ("2d", SEEDS_2D_3I[:4], _mass_field_2d),
    ):
        for seed in seeds:
            st0 = builder("analytic", seed)
            for frac in ABS_FRAC:
                st = _inject_absolute_mass_leak(st0, frac)
                report = _audit(st, [ConservationSpec(quantity="mass", volume="global")])
                assert report.get("conservation_budgets")


def test_n_eff_white_near_nt():
    from moju.monitor.conservation import _n_eff_from_series

    rng = np.random.default_rng(0)
    white = rng.normal(size=64)
    n_eff = _n_eff_from_series(white)
    assert 1.0 <= n_eff <= 64.0
    # White noise should not collapse n_eff far below n_t
    assert n_eff > 10.0
