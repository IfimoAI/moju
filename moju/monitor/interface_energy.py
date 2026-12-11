"""
FSI interface energy balance check (Moju 2.10.0 Item 7).

``F_fluid`` must be the **physical** fluid force. For solvers that use artificial
added mass, pass the force **without** the ``m_a · ÿ*`` term; including that
term will generally **Flag** a consistent case.

Default ``scale="structural"`` normalizes by structural mechanical power so a
contaminated force cannot inflate the denominator. ``scale="registered"`` uses
``RMS(|F·ẏ|)`` and can mask added-mass contamination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np

TAU_E = 0.05
EPS_E = 1e-12
N_BLOCKS = 8
SCALE_REGISTERED = "registered"
SCALE_STRUCTURAL = "structural"


@dataclass
class InterfaceEnergySpec:
    r"""
    Interface energy residual between fluid work and structural energy change.

    Parameters
    ----------
    F_fluid :
        Physical fluid force on the structure. Do **not** include artificial
        added-mass contributions ``m_a · ÿ*`` used inside some loosely coupled
        FSI schemes; those belong to the numerical solver, not the physical
        interface force.
    scale :
        Default ``"structural"`` — \(E_{\mathrm{scale}}\) uses structural force
        \(m\ddot y+c\dot y+ky\) so a contaminated \(F\) cannot inflate the
        denominator. Optional ``"registered"`` — uses \(F\) itself
        (\(\max(\mathrm{RMS}(|F\dot y|)\cdot|W|,\ldots)\)); **warning:** can mask
        artificial added-mass contamination of \(F_{\mathrm{fluid}}\).
    """

    y: Any
    F_fluid: Any
    m: float
    k: float
    c: float = 0.0
    dt: Optional[float] = None
    t_range: Optional[Tuple[float, float]] = None
    tau_E: float = TAU_E
    scale: str = SCALE_STRUCTURAL
    name: str = "interface_energy"


def _deriv(y: np.ndarray, dt: float) -> np.ndarray:
    return np.gradient(y, dt)


def _trapz(y: np.ndarray, dt: float) -> float:
    return float(np.trapezoid(y, dx=dt) if hasattr(np, "trapezoid") else np.trapz(y, dx=dt))


def _window_slice(
    n: int, dt: float, t_range: Optional[Tuple[float, float]]
) -> Tuple[int, int]:
    if t_range is None:
        return 0, n
    t = np.arange(n, dtype=float) * dt
    m = (t >= float(t_range[0])) & (t <= float(t_range[1]))
    if not np.any(m):
        return 0, 0
    i0 = int(np.argmax(m))
    i1 = int(n - np.argmax(m[::-1]))
    return i0, i1


def _E_scale(
    y: np.ndarray,
    F: np.ndarray,
    dt: float,
    m: float,
    c: float,
    k: float,
    scale: str,
) -> float:
    ydot = _deriv(y, dt)
    T = abs(dt * (y.size - 1))
    mode = str(scale or SCALE_REGISTERED).lower()
    if mode == SCALE_STRUCTURAL:
        yddot = _deriv(ydot, dt)
        F_ref = m * yddot + c * ydot + k * y
    elif mode == SCALE_REGISTERED:
        F_ref = F
    else:
        raise ValueError(f"InterfaceEnergySpec.scale must be '{SCALE_REGISTERED}' or '{SCALE_STRUCTURAL}', got {scale!r}")
    power = np.abs(F_ref * ydot)
    return max(
        float(np.sqrt(np.mean(power**2)) * T),
        0.5 * float(k) * float(np.mean(y**2)),
        EPS_E,
    )


def _R_on_window(
    y: np.ndarray,
    F: np.ndarray,
    dt: float,
    m: float,
    c: float,
    k: float,
    scale: str = SCALE_REGISTERED,
) -> Tuple[float, float, float]:
    ydot = _deriv(y, dt)
    W_fluid = _trapz(F * ydot, dt)
    E = 0.5 * m * ydot**2 + 0.5 * k * y**2
    damp = _trapz(c * ydot**2, dt)
    delta_E = float(E[-1] - E[0] + damp)
    E_scale = _E_scale(y, F, dt, m, c, k, scale)
    R = abs(W_fluid - delta_E) / E_scale
    return float(R), float(W_fluid), float(E_scale)


def evaluate_interface_energy(
    state: Mapping[str, Any],
    specs: Sequence[InterfaceEnergySpec],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        y = np.asarray(spec.y if not isinstance(spec.y, str) else state[spec.y], dtype=float).reshape(-1)
        F = np.asarray(
            spec.F_fluid if not isinstance(spec.F_fluid, str) else state[spec.F_fluid],
            dtype=float,
        ).reshape(-1)
        dt = float(spec.dt or state.get("ht") or state.get("dt") or 1.0)
        scale = str(getattr(spec, "scale", SCALE_STRUCTURAL) or SCALE_STRUCTURAL)
        i0, i1 = _window_slice(y.size, dt, spec.t_range)
        if i1 - i0 < 32:
            rows.append(
                {
                    "name": spec.name,
                    "verdict": "Not assessable",
                    "reason": "window_too_short",
                    "R": float("nan"),
                    "scale": scale,
                }
            )
            continue
        yw, Fw = y[i0:i1], F[i0:i1]
        K = min(N_BLOCKS, max(2, (i1 - i0) // 32))
        bl = (i1 - i0) // K
        Rs = []
        for k in range(K):
            a = k * bl
            b = (k + 1) * bl if k < K - 1 else (i1 - i0)
            if b - a < 8:
                continue
            Rk, _, _ = _R_on_window(
                yw[a:b], Fw[a:b], dt, float(spec.m), float(spec.c), float(spec.k), scale
            )
            Rs.append(Rk)
        R, Wf, Esc = _R_on_window(
            yw, Fw, dt, float(spec.m), float(spec.c), float(spec.k), scale
        )
        if len(Rs) >= 2:
            from scipy.stats import t as student_t

            s = float(np.std(Rs, ddof=1))
            se = s / np.sqrt(len(Rs))
            U90 = float(student_t.ppf(0.95, len(Rs) - 1)) * se
        else:
            U90 = 0.0
        tau = float(spec.tau_E)
        if R + U90 < tau:
            verdict = "Pass"
        elif R - U90 >= tau:
            verdict = "Flag"
        else:
            verdict = "Not assessable"
        rows.append(
            {
                "name": spec.name,
                "verdict": verdict,
                "R": R,
                "U90": U90,
                "W_fluid": Wf,
                "E_scale": Esc,
                "tau_E": tau,
                "K": len(Rs),
                "scale": scale,
                "F_fluid_requirement": "physical_force_without_artificial_added_mass",
            }
        )
    return rows


def attach_interface_energy(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    interface_energy_specs: Sequence[Any],
) -> List[Dict[str, Any]]:
    specs = [
        s if isinstance(s, InterfaceEnergySpec) else InterfaceEnergySpec(**dict(s))
        for s in interface_energy_specs
    ]
    rows = evaluate_interface_energy(state, specs)
    bucket = residuals.setdefault("interface_energy", {})
    for row in rows:
        bucket[row["name"]] = np.asarray([float(row.get("R") or 0.0)], dtype=float)
        row["residual_key"] = f"interface_energy/{row['name']}"
    return rows


__all__ = [
    "InterfaceEnergySpec",
    "TAU_E",
    "SCALE_REGISTERED",
    "SCALE_STRUCTURAL",
    "evaluate_interface_energy",
    "attach_interface_energy",
]
