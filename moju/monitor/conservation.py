"""
Opt-in integral conservation budgets (Moju 2.7.0 item 3).

Category ``conservation`` appears only when specs are provided. An imbalance is
compared to an estimated error floor; the scored residual is the ratio
``|imbalance| / error_floor`` (scale_k = 1). Design flag threshold κ = 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import jax.numpy as jnp
import numpy as np

ArrayLike = Any

FAILURE_MASS = "conservation_mass"
FAILURE_MOMENTUM = "conservation_momentum"
FAILURE_ENERGY = "conservation_energy"

KAPPA = 3.0  # fixed design threshold: flag when |imbalance| > κ × error_floor

_FAILURE_BY_QUANTITY = {
    "mass": FAILURE_MASS,
    "momentum": FAILURE_MOMENTUM,
    "energy": FAILURE_ENERGY,
}


@dataclass
class ConservationSpec:
    quantity: str  # mass|momentum|energy
    volume: Union[str, Mapping[str, Any]] = "global"
    law_hints: Optional[Sequence[str]] = None
    name: Optional[str] = None


def _as_array(v: Any) -> jnp.ndarray:
    return jnp.asarray(v)


def _volume_id(volume: Union[str, Mapping[str, Any]]) -> str:
    if isinstance(volume, str):
        return volume
    return str(volume.get("name") or volume.get("id") or "control")


def _volume_mask(shape: Tuple[int, ...], volume: Union[str, Mapping[str, Any]]) -> np.ndarray:
    if isinstance(volume, str) or (isinstance(volume, Mapping) and str(volume.get("name", "global")).lower() == "global" and "mask" not in volume and "bounds" not in volume):
        if isinstance(volume, str) and volume.lower() != "global":
            # named non-global without mask → full domain unless bounds later
            pass
        return np.ones(shape, dtype=bool)
    assert isinstance(volume, Mapping)
    if "mask" in volume:
        return np.asarray(volume["mask"], dtype=bool)
    if "bounds" in volume:
        # bounds apply on last axis (x): {"bounds": (i0, i1)} half-open
        i0, i1 = volume["bounds"]
        m = np.zeros(shape, dtype=bool)
        m[..., int(i0) : int(i1)] = True
        return m
    return np.ones(shape, dtype=bool)


def _trapz_dx(field: np.ndarray, hx: float, mask: np.ndarray) -> np.ndarray:
    """Trapezoid integral over last axis; returns integral with last axis removed."""
    f = np.asarray(field, dtype=float)
    m = np.asarray(mask, dtype=bool)
    masked = np.where(m, f, 0.0)
    # trapz weights on last axis
    n = masked.shape[-1]
    if n == 0:
        return np.zeros(masked.shape[:-1], dtype=float)
    w = np.ones(n, dtype=float)
    if n >= 2:
        w[0] = 0.5
        w[-1] = 0.5
    # zero weights outside any True in the column? Use pointwise mask * w
    # For simplicity: integrate masked values with trapz weights where mask True
    w_b = np.broadcast_to(w, masked.shape)
    w_eff = np.where(m, w_b, 0.0)
    return np.sum(masked * w_eff, axis=-1) * float(hx)


def _dt_central(series: np.ndarray, ht: float) -> np.ndarray:
    """Central time derivative; one-sided at ends. series shape (nt, ...)."""
    s = np.asarray(series, dtype=float)
    out = np.zeros_like(s)
    if s.shape[0] < 2:
        return out
    out[1:-1] = (s[2:] - s[:-2]) / (2.0 * ht)
    out[0] = (s[1] - s[0]) / ht
    out[-1] = (s[-1] - s[-2]) / ht
    return out


def _resolve_fields(
    state: Mapping[str, Any],
    quantity: str,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Return (density_or_field, flux_last_axis, source) for the quantity.

    Conventions (1D):
    - mass: rho (or u), flux = rho_u or u_flux, source = mass_source
    - momentum: momentum or rho*u, flux = momentum_flux, source = momentum_source
    - energy: energy or e, flux = energy_flux, source = energy_source
    """
    q = quantity.lower()
    if q == "mass":
        dens = state.get("rho", state.get("mass", state.get("u")))
        flux = state.get("rho_u", state.get("mass_flux", state.get("u_flux")))
        src = state.get("mass_source", state.get("S_mass"))
    elif q == "momentum":
        dens = state.get("momentum", state.get("rho_u", state.get("u")))
        flux = state.get("momentum_flux", state.get("u_flux"))
        src = state.get("momentum_source", state.get("S_momentum"))
    elif q == "energy":
        dens = state.get("energy", state.get("e", state.get("E")))
        flux = state.get("energy_flux", state.get("e_flux"))
        src = state.get("energy_source", state.get("S_energy"))
    else:
        raise ValueError(f"unsupported ConservationSpec.quantity {quantity!r}")
    if dens is None:
        raise KeyError(f"conservation {q}: density/field missing from state")
    dens_a = np.asarray(dens, dtype=float)
    if dens_a.ndim >= 2 and dens_a.shape[-1] == 1:
        dens_a = dens_a[..., 0]
    flux_a = None if flux is None else np.asarray(flux, dtype=float)
    if flux_a is not None and flux_a.ndim >= 2 and flux_a.shape[-1] == 1:
        flux_a = flux_a[..., 0]
    src_a = None if src is None else np.asarray(src, dtype=float)
    if src_a is not None and src_a.ndim >= 2 and src_a.shape[-1] == 1:
        src_a = src_a[..., 0]
    return dens_a, flux_a, src_a


def _spacing(state: Mapping[str, Any], constants: Mapping[str, Any]) -> Tuple[float, float]:
    hx = float(constants.get("hx", 0.0) or 0.0)
    ht = float(constants.get("ht", 0.0) or 0.0)
    if hx <= 0.0 and "x" in state:
        x = np.asarray(state["x"]).reshape(-1)
        if x.size >= 2:
            hx = float(abs(x[1] - x[0]))
    if ht <= 0.0 and "t" in state:
        t = np.asarray(state["t"]).reshape(-1)
        if t.size >= 2:
            ht = float(abs(t[1] - t[0]))
    if hx <= 0.0:
        hx = 1.0
    if ht <= 0.0:
        ht = 1.0
    return hx, ht


def estimate_error_floor(
    dens: np.ndarray,
    flux: Optional[np.ndarray],
    src: Optional[np.ndarray],
    *,
    hx: float,
    ht: float,
    mask: np.ndarray,
) -> float:
    """
    Pre-registered floor estimator: quadrature scale + time-diff truncation proxy.

    E ≈ eps_quad * (|∫ρ| + |∮F| + |∫S|) / n_t  +  truncation on d/dt via ht² proxy.
    """
    dens = np.asarray(dens, dtype=float)
    # Integral magnitude scale
    integ = _trapz_dx(np.abs(dens), hx, mask)
    integ_mean = float(np.mean(np.abs(integ))) if integ.size else 0.0
    flux_scale = 0.0
    if flux is not None:
        # surface contribution scale: |F_right - F_left| over masked faces
        f = np.asarray(flux, dtype=float)
        # approximate boundary flux difference for 1D volume
        left = f[..., 0] if f.ndim >= 1 else f
        right = f[..., -1] if f.ndim >= 1 else f
        # only count if mask includes those faces
        m_left = bool(np.any(mask[..., 0])) if mask.ndim >= 1 else True
        m_right = bool(np.any(mask[..., -1])) if mask.ndim >= 1 else True
        face = 0.0
        if m_left:
            face += float(np.mean(np.abs(left)))
        if m_right:
            face += float(np.mean(np.abs(right)))
        flux_scale = face
    # Trapezoid / FD relative floors (pre-registered). Source magnitude is part of
    # the budget identity, not the numerical error floor — otherwise injected leaks
    # inflate the floor and cancel detection (amplitudes are × clean-twin floor).
    eps_quad = 1.0e-6
    floor = eps_quad * (integ_mean + flux_scale) + 1.0e-12
    floor += 1.0e-8 * (integ_mean / max(ht, 1.0e-12) + flux_scale / max(hx, 1.0e-12))
    return float(max(floor, 1.0e-12))


def evaluate_conservation_specs(
    state: Mapping[str, Any],
    specs: Sequence[ConservationSpec],
    constants: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[Dict[str, Any]]]:
    constants = dict(constants or {})
    out: Dict[str, jnp.ndarray] = {}
    budgets: List[Dict[str, Any]] = []
    hx, ht = _spacing(state, constants)

    for i, spec in enumerate(specs):
        q = str(spec.quantity).strip().lower()
        if q not in _FAILURE_BY_QUANTITY:
            raise ValueError(f"unsupported quantity {spec.quantity!r}")
        dens, flux, src = _resolve_fields(state, q)
        if dens.ndim == 1:
            # promote to (1, nx)
            dens = dens[None, ...]
            if flux is not None and flux.ndim == 1:
                flux = flux[None, ...]
            if src is not None and src.ndim == 1:
                src = src[None, ...]
        mask = _volume_mask(dens.shape, spec.volume)
        vol_id = _volume_id(spec.volume)

        # Mass-like budget: d/dt ∫ dens + (F_right - F_left) - ∫ S  ≈ 0
        integ = _trapz_dx(dens, hx, mask)  # (nt,)
        d_dt = _dt_central(integ, ht)
        surface = np.zeros_like(d_dt)
        if flux is not None:
            f = np.asarray(flux, dtype=float)
            # 1D control volume: outflow at right minus inflow at left
            surface = f[..., -1] - f[..., 0]
        source_int = np.zeros_like(d_dt)
        if src is not None:
            source_int = _trapz_dx(np.asarray(src, dtype=float), hx, mask)

        imbalance_t = d_dt + surface - source_int
        # Reduce to a scalar budget residual (RMS over time)
        imbalance = float(np.sqrt(np.mean(imbalance_t**2))) if imbalance_t.size else 0.0
        e_floor = estimate_error_floor(dens, flux, src, hx=hx, ht=ht, mask=mask)
        # Allow caller override via constants
        if "conservation_error_floor" in constants:
            e_floor = float(constants["conservation_error_floor"])
        ratio = float(abs(imbalance) / max(e_floor, 1.0e-12))
        flat_tail = spec.name or f"{q}/{vol_id}"
        # Scored residual = ratio (scale_k fixed to 1.0 in auditor)
        out[flat_tail] = jnp.asarray([ratio], dtype=float)
        budgets.append(
            {
                "quantity": q,
                "volume_id": vol_id,
                "imbalance": imbalance,
                "error_floor": e_floor,
                "ratio": ratio,
                "failure_type": _FAILURE_BY_QUANTITY[q],
                "kappa": KAPPA,
                "residual_key": f"conservation/{flat_tail}",
            }
        )
    return out, budgets


def attach_conservation_residuals(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    conservation_specs: Optional[Sequence[Any]] = None,
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    specs = [_coerce(s) for s in (conservation_specs or [])]
    if not specs:
        return []
    cmap, budgets = evaluate_conservation_specs(state, specs, constants)
    if cmap:
        residuals["conservation"] = cmap
    return budgets


def _coerce(spec: Any) -> ConservationSpec:
    if isinstance(spec, ConservationSpec):
        return spec
    if isinstance(spec, Mapping):
        return ConservationSpec(
            quantity=str(spec["quantity"]),
            volume=spec.get("volume", "global"),
            law_hints=spec.get("law_hints"),
            name=spec.get("name"),
        )
    raise TypeError(f"unsupported ConservationSpec: {type(spec).__name__}")


__all__ = [
    "ConservationSpec",
    "KAPPA",
    "FAILURE_MASS",
    "FAILURE_MOMENTUM",
    "FAILURE_ENERGY",
    "estimate_error_floor",
    "evaluate_conservation_specs",
    "attach_conservation_residuals",
]
