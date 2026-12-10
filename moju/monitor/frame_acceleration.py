"""
Opt-in frame-acceleration source for body-frame momentum audits (Strakeline S1).

Conservation: writes ``momentum_source`` / composes with existing source as
``S = -ρ a_frame`` (+ optional Coriolis ``-ρ ω×u``).

Law residual: when enabled, adds ``+ a_frame`` (+ Coriolis) to momentum-law
residuals so non-inertial solutions are admissible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, MutableMapping, Optional, Sequence, Union

import numpy as np

ArrayOrCallable = Union[Any, Callable[..., Any]]


@dataclass
class FrameAccelerationSpec:
    """Body-frame acceleration (and optional rotation rate)."""

    a_frame: ArrayOrCallable
    omega: Optional[ArrayOrCallable] = None
    rho_key: str = "rho"
    u_key: str = "u"
    apply_to_conservation: bool = True
    apply_to_laws: bool = True


def _eval_field(value: ArrayOrCallable, state: Mapping[str, Any]) -> np.ndarray:
    if callable(value):
        out = value(state)
    else:
        out = value
    return np.asarray(out, dtype=float)


def frame_source_density(
    spec: FrameAccelerationSpec,
    state: Mapping[str, Any],
) -> np.ndarray:
    """Return volumetric momentum source S = -ρ a (+ optional -ρ ω×u)."""
    a = _eval_field(spec.a_frame, state)
    rho = np.asarray(state.get(spec.rho_key, 1.0), dtype=float)
    if np.ndim(rho) == 0:
        rho = np.full(np.shape(a)[: max(np.ndim(a) - 1, 0)] or a.shape, float(rho))
    # Broadcast ρ onto acceleration components
    while np.ndim(rho) < np.ndim(a) - (1 if np.ndim(a) >= 1 and a.shape[-1] <= 3 else 0):
        # a may be (...,) scalar accel along x, or (..., d)
        break
    if np.ndim(a) >= 1 and a.shape[-1] in (1, 2, 3) and np.ndim(rho) == np.ndim(a) - 1:
        S = -rho[..., None] * a
    else:
        S = -rho * a
    if spec.omega is not None and spec.u_key in state:
        omega = _eval_field(spec.omega, state)
        u = np.asarray(state[spec.u_key], dtype=float)
        # Coriolis -ρ ω × u (2D: ω scalar about z → (-ω u_y, ω u_x))
        if np.ndim(omega) == 0 or (np.ndim(omega) >= 1 and np.asarray(omega).shape[-1:] == ()):
            w = np.asarray(omega, dtype=float)
            if u.shape[-1] >= 2:
                cor = np.zeros_like(u)
                cor[..., 0] = -w * u[..., 1]
                cor[..., 1] = w * u[..., 0]
                if np.ndim(rho) == np.ndim(u) - 1:
                    S = S - rho[..., None] * cor
                else:
                    S = S - rho * cor
        else:
            # 3D ω vector
            w = np.asarray(omega, dtype=float)
            cor = np.cross(w, u)
            if np.ndim(rho) == np.ndim(u) - 1:
                S = S - rho[..., None] * cor
            else:
                S = S - rho * cor
    return np.asarray(S, dtype=float)


def apply_frame_source_to_state(
    state: Mapping[str, Any],
    spec: Optional[FrameAccelerationSpec],
) -> Dict[str, Any]:
    """Return a shallow-copied state with composed ``momentum_source``."""
    out = dict(state)
    if spec is None or not spec.apply_to_conservation:
        return out
    S = frame_source_density(spec, out)
    key = "momentum_source"
    if key in out and out[key] is not None:
        out[key] = np.asarray(out[key], dtype=float) + S
    elif "S_momentum" in out and out["S_momentum"] is not None:
        out["S_momentum"] = np.asarray(out["S_momentum"], dtype=float) + S
    else:
        out[key] = S
    return out


def frame_law_correction(
    spec: Optional[FrameAccelerationSpec],
    state: Mapping[str, Any],
) -> Optional[np.ndarray]:
    """
    Additive correction for inertial momentum residuals: ``+ a_frame`` (+ Coriolis
    contribution ``+ ω×u``) so that LHS_inertial + correction = 0 in the body frame.
    """
    if spec is None or not spec.apply_to_laws:
        return None
    a = _eval_field(spec.a_frame, state)
    corr = np.asarray(a, dtype=float)
    if spec.omega is not None and spec.u_key in state:
        omega = _eval_field(spec.omega, state)
        u = np.asarray(state[spec.u_key], dtype=float)
        w = np.asarray(omega, dtype=float)
        if np.ndim(w) == 0 or w.shape == ():
            if u.shape[-1] >= 2:
                cor = np.zeros_like(u)
                cor[..., 0] = -float(w) * u[..., 1]
                cor[..., 1] = float(w) * u[..., 0]
                # residual_inertial should equal -a - ω×u; add a + ω×u
                if corr.shape == cor.shape:
                    corr = corr + cor
                elif corr.shape == u.shape[:-1] or corr.ndim < u.ndim:
                    # scalar/1D a along x only — expand
                    full = np.zeros_like(u)
                    full[..., 0] = corr if corr.shape == u.shape[:-1] else np.broadcast_to(corr, u.shape[:-1])
                    corr = full + cor
        else:
            corr = corr + np.cross(w, u)
    return corr


def inject_frame_into_residuals(
    residuals: MutableMapping[str, Any],
    correction: Optional[np.ndarray],
    *,
    momentum_key_substrings: Sequence[str] = ("momentum", "navier_stokes", "newtonian"),
) -> None:
    """Add frame correction into nested or flat law residual entries that look like momentum."""
    if correction is None:
        return
    for key in list(residuals.keys()):
        low = str(key).lower()
        if low.startswith("laws/"):
            low = low[len("laws/") :]
        if not any(s in low for s in momentum_key_substrings):
            continue
        if low in ("frame_momentum",):
            continue
        val = np.asarray(residuals[key], dtype=float)
        c = correction
        try:
            residuals[key] = val + c
        except ValueError:
            if c.ndim == 0:
                residuals[key] = val + float(c)
            elif val.ndim >= 1 and c.shape == val.shape[:-1]:
                residuals[key] = val + c[..., None]
            else:
                residuals[key] = val + np.reshape(c, val.shape)


__all__ = [
    "FrameAccelerationSpec",
    "frame_source_density",
    "apply_frame_source_to_state",
    "frame_law_correction",
    "inject_frame_into_residuals",
]
