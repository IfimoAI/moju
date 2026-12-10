"""
Opt-in force–field consistency on a masked body surface (Strakeline S2).

Mismatch ``R = |F_pred - F_ref| / F_scale`` with ``F_scale = ½ ρ U² D``
(or the stated nondimensional equivalent). Flag when
``RMS(R) ≥ κ_F · max(E_interp, E_noise, ε_F)``, κ_F=3, ε_F=1e-2, C_interp=1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Union

import numpy as np

ArrayOrCallable = Union[Any, Callable[..., Any]]

EPS_F = 1e-2
KAPPA_F = 3.0
C_INTERP = 1.0


@dataclass
class ForceFieldSpec:
    mask: Any
    force_ref: ArrayOrCallable
    force_scale: ArrayOrCallable
    p_key: str = "p"
    u_key: str = "u"
    nu: Optional[float] = None
    name: str = "cylinder"


def _eval(value: ArrayOrCallable, state: Mapping[str, Any]) -> np.ndarray:
    if callable(value):
        return np.asarray(value(state), dtype=float)
    return np.asarray(value, dtype=float)


def _surface_force(state: Mapping[str, Any], spec: ForceFieldSpec) -> np.ndarray:
    """
    Surface force on the mask.

    Prefer ``state['surface_force']`` when provided (analytic fixture traction
    integral). Otherwise integrate ``-p n`` on the masked ring with segment
    weight ``ds = sqrt(hx hy)`` and optional viscous ``ν u / hx`` term.
    """
    if "surface_force" in state:
        return np.asarray(state["surface_force"], dtype=float)

    mask = np.asarray(spec.mask, dtype=bool)
    p = np.asarray(state[spec.p_key], dtype=float)
    hx = float(state.get("hx", 1.0))
    hy = float(state.get("hy", hx))
    ds = float(np.sqrt(max(hx * hy, 0.0)))
    x = np.asarray(state["x"], dtype=float)
    y = np.asarray(state["y"], dtype=float)
    xc = float(state.get("xc", 0.5 * (x[0] + x[-1])))
    yc = float(state.get("yc", 0.5 * (y[0] + y[-1])))
    X, Y = np.meshgrid(x, y, indexing="xy")
    nx_c = X - xc
    ny_c = Y - yc
    norm = np.sqrt(nx_c**2 + ny_c**2) + 1e-30
    nx_u, ny_u = nx_c / norm, ny_c / norm

    def _one(pi, ui=None):
        m = mask if mask.shape == pi.shape else np.broadcast_to(mask, pi.shape)
        Fx = -float(np.sum(pi[m] * nx_u[m])) * ds
        Fy = -float(np.sum(pi[m] * ny_u[m])) * ds
        if spec.nu is not None and ui is not None:
            if ui.ndim == 3 and ui.shape[-1] >= 2:
                ux, uy = ui[..., 0], ui[..., 1]
            else:
                ux, uy = ui, np.zeros_like(ui)
            Fx += float(spec.nu) * float(np.sum(ux[m] / max(hx, 1e-30) * nx_u[m])) * ds
            Fy += float(spec.nu) * float(np.sum(uy[m] / max(hx, 1e-30) * ny_u[m])) * ds
        return Fx, Fy

    if p.ndim == 3:
        u = state.get(spec.u_key)
        out = np.zeros((p.shape[0], 2), dtype=float)
        for it in range(p.shape[0]):
            ui = None if u is None else np.asarray(u[it], dtype=float)
            out[it] = _one(p[it], ui)
        return out
    u = state.get(spec.u_key)
    ui = None if u is None else np.asarray(u, dtype=float)
    return np.asarray(_one(p, ui), dtype=float)


def _interp_error(state: Mapping[str, Any], f_scale: float) -> float:
    hx = float(state.get("hx", 1.0))
    u = state.get("u")
    if u is None:
        return float(C_INTERP) * hx / max(abs(f_scale), 1e-30)
    ua = np.asarray(u, dtype=float)
    # Spatial gradient only (not vector-component axis).
    if ua.ndim >= 4:
        # (nt, ny, nx, d)
        gu = float(np.max(np.abs(np.diff(ua, axis=-2)))) / max(hx, 1e-30)
    elif ua.ndim == 3:
        # (ny, nx, d) or (nt, ny, nx)
        if ua.shape[-1] in (1, 2, 3) and ua.shape[-1] < min(ua.shape[:-1] or [99]):
            gu = float(np.max(np.abs(np.diff(ua, axis=-2)))) / max(hx, 1e-30)
        else:
            gu = float(np.max(np.abs(np.diff(ua, axis=-1)))) / max(hx, 1e-30)
    elif ua.ndim == 2:
        gu = float(np.max(np.abs(np.diff(ua, axis=-1)))) / max(hx, 1e-30)
    else:
        gu = 0.0
    return float(C_INTERP) * hx * gu / max(abs(f_scale), 1e-30)


def evaluate_force_field(
    state: Mapping[str, Any],
    specs: Sequence[ForceFieldSpec],
    *,
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    del constants  # reserved
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        f_pred = np.asarray(_surface_force(state, spec), dtype=float)
        f_ref = np.asarray(_eval(spec.force_ref, state), dtype=float)
        f_scale = np.asarray(_eval(spec.force_scale, state), dtype=float)
        if f_pred.ndim == 1:
            f_pred = f_pred.reshape(1, -1)
        if f_ref.ndim == 1:
            f_ref = np.broadcast_to(f_ref, f_pred.shape).copy()
        if f_scale.ndim == 0:
            scales = np.full(f_pred.shape[0], float(f_scale))
            scale0 = float(f_scale)
        else:
            scales = np.asarray(f_scale, dtype=float).reshape(-1)
            if scales.size == 1:
                scales = np.full(f_pred.shape[0], float(scales[0]))
            scale0 = float(np.mean(np.abs(scales))) or 1.0
        R = np.linalg.norm(f_pred - f_ref, axis=-1) / np.maximum(np.abs(scales), 1e-30)
        rms_R = float(np.sqrt(np.mean(R**2)))
        e_interp = _interp_error(state, scale0)
        e_noise = float(np.sqrt(np.mean(np.diff(R) ** 2))) * 0.5 if R.size >= 3 else 0.0
        e_floor = max(e_interp, e_noise, float(EPS_F))
        flagged = bool(rms_R + 1e-12 >= float(KAPPA_F) * e_floor)
        rows.append(
            {
                "name": spec.name,
                "force_pred": f_pred,
                "force_ref": f_ref,
                "force_scale": scales,
                "relative_mismatch": rms_R,
                "mismatch_series": R,
                "error_floor": e_floor,
                "E_interp": e_interp,
                "E_noise": e_noise,
                "flagged": flagged,
                "kappa": KAPPA_F,
                "C_interp": C_INTERP,
            }
        )
    return rows


def attach_force_field_residuals(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    force_field_specs: Sequence[Any],
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    specs = [
        s if isinstance(s, ForceFieldSpec) else ForceFieldSpec(**dict(s)) for s in force_field_specs
    ]
    rows = evaluate_force_field(state, specs, constants=constants)
    bucket = residuals.setdefault("force_field", {})
    for row in rows:
        ratio = float(row["relative_mismatch"]) / max(float(row["error_floor"]) / KAPPA_F, 1e-30)
        bucket[row["name"]] = np.asarray([ratio], dtype=float)
        row["residual_key"] = f"force_field/{row['name']}"
        row["ratio"] = ratio
    return rows


__all__ = [
    "ForceFieldSpec",
    "EPS_F",
    "KAPPA_F",
    "C_INTERP",
    "evaluate_force_field",
    "attach_force_field_residuals",
]
