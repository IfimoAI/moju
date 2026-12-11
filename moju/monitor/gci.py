"""
Grid Convergence Index (GCI) after Celik et al., J. Fluids Eng. 130, 078001 (2008).

Reference: I. B. Celik, U. Ghia, P. J. Roache, C. J. Freitas, H. Coleman, P. E. Raad,
“Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD
Applications,” ASME J. Fluids Eng. 130(7), 078001 (2008), doi:10.1115/1.2960953.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

DEFAULT_FS = 1.25


def representative_h(
    n_cells: Sequence[float],
    *,
    dim: int = 2,
) -> np.ndarray:
    """
    Representative mesh size from cell counts (Eqs. 1–2).

    For uniform cells, ``h = N^{-1/dim}`` (up to a constant that cancels in ratios).
    """
    n = np.asarray(n_cells, dtype=float)
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    return n ** (-1.0 / float(dim))


def _solve_p(r21: float, r32: float, eps21: float, eps32: float, *, max_iter: int = 100) -> float:
    """Fixed-point iteration for apparent order p (Eq. 3)."""
    if abs(eps21) < 1e-30 or abs(eps32) < 1e-30:
        return float("nan")
    s = float(np.sign(eps32 / eps21))
    # Initial guess: first term of Eq. 3a
    p = float(np.abs(np.log(np.abs(eps32 / eps21))) / np.log(r21))
    for _ in range(max_iter):
        rp21 = r21**p
        rp32 = r32**p
        # q(p) = ln((r21^p - s)/(r32^p - s))
        num = rp21 - s
        den = rp32 - s
        if abs(den) < 1e-30 or num * den <= 0:
            # Fall back when signs make q undefined
            q = 0.0
        else:
            q = float(np.log(num / den))
        p_new = float(np.abs(np.log(np.abs(eps32 / eps21)) + q) / np.log(r21))
        if abs(p_new - p) < 1e-10:
            return p_new
        p = p_new
    return p


def gci(
    phi: Sequence[float],
    h: Optional[Sequence[float]] = None,
    n_cells: Optional[Sequence[int]] = None,
    *,
    dim: int = 2,
    safety_factor: float = DEFAULT_FS,
) -> Dict[str, Any]:
    """
    Three-grid GCI for solutions ordered fine → coarse (``phi[0]`` finest).

    Provide either ``h`` (representative sizes, fine→coarse) or ``n_cells``
    (cell counts; ``h`` from :func:`representative_h`).
    """
    phi_a = np.asarray(phi, dtype=float).reshape(-1)
    if phi_a.size != 3:
        raise ValueError("gci requires exactly three phi values (fine, mid, coarse)")
    if h is not None:
        h_a = np.asarray(h, dtype=float).reshape(-1)
        if h_a.size != 3:
            raise ValueError("h must have three entries")
    elif n_cells is not None:
        h_a = representative_h(n_cells, dim=dim)
        # Ensure fine→coarse: smallest h first
        order = np.argsort(h_a)
        h_a = h_a[order]
        phi_a = phi_a[order]
    else:
        raise ValueError("Provide h or n_cells")

    # Enforce fine→coarse by h
    order = np.argsort(h_a)
    h_a = h_a[order]
    phi_a = phi_a[order]
    phi1, phi2, phi3 = map(float, phi_a)
    h1, h2, h3 = map(float, h_a)
    r21 = h2 / h1
    r32 = h3 / h2
    eps21 = phi2 - phi1
    eps32 = phi3 - phi2

    out: Dict[str, Any] = {
        "phi": [phi1, phi2, phi3],
        "h": [h1, h2, h3],
        "r21": r21,
        "r32": r32,
        "eps21": eps21,
        "eps32": eps32,
        "safety_factor": float(safety_factor),
    }

    if not np.isfinite(eps21) or not np.isfinite(eps32):
        out.update({"verdict": "Not assessable", "reason": "nonfinite_eps", "p": float("nan")})
        return out
    if abs(eps21) < 1e-30 or abs(eps32) < 1e-30:
        out.update({"verdict": "Not assessable", "reason": "eps_near_zero", "p": float("nan")})
        return out

    ratio = eps32 / eps21
    oscillatory = bool(ratio < 0.0)
    p = _solve_p(r21, r32, eps21, eps32)
    out["p"] = p
    out["oscillatory_convergence"] = oscillatory

    if not np.isfinite(p) or p <= 0.0:
        out.update({"verdict": "Divergent", "reason": "bad_p"})
        return out
    # Unphysical observed order (well outside typical formal 1–4 schemes).
    if p < 0.05 or p > 8.0:
        out.update({"verdict": "Divergent", "reason": "unphysical_p"})
        return out

    rp = r21**p
    if abs(rp - 1.0) < 1e-8:
        out.update({"verdict": "Divergent", "reason": "rp_near_one"})
        return out

    phi_ext21 = (rp * phi1 - phi2) / (rp - 1.0)
    ea21 = abs((phi1 - phi2) / phi1) if abs(phi1) > 1e-30 else float("nan")
    eext21 = (
        abs((phi_ext21 - phi1) / phi_ext21) if abs(phi_ext21) > 1e-30 else float("nan")
    )
    gci_fine = float(safety_factor) * ea21 / abs(rp - 1.0)

    out.update(
        {
            "phi_ext21": float(phi_ext21),
            "ea21": float(ea21),
            "eext21": float(eext21),
            "GCI_fine21": float(gci_fine),
        }
    )

    # Divergent if extrapolated jump explodes vs observed step
    if abs(phi1 - phi2) > 1e-30 and abs(phi_ext21 - phi1) > 10.0 * abs(phi1 - phi2):
        out.update({"verdict": "Divergent", "reason": "extrapolation_explosion"})
        return out

    if oscillatory:
        out["verdict"] = "Oscillatory"
    else:
        out["verdict"] = "Monotonic"
    return out


# ---------------------------------------------------------------------------
# Celik et al. (2008) Table 1 — digits quoted from the ASME source text
# (doi:10.1115/1.2960953), not from memory.
# ---------------------------------------------------------------------------
CELIK_2008_TABLE1 = {
    "monotonic_reattachment": {
        "N": (18000, 8000, 4500),
        "r21": 1.5,
        "r32": 1.333,
        "phi": (6.063, 5.972, 5.863),
        "p": 1.53,
        "phi_ext21": 6.1685,
        "ea21": 0.015,  # 1.5%
        "eext21": 0.017,  # 1.7%
        "GCI_fine21": 0.022,  # 2.2%
    },
    "p_lt_1_velocity": {
        "N": (18000, 4500, 980),
        "r21": 2.0,
        "r32": 2.143,
        "phi": (10.7880, 10.7250, 10.6050),
        "p": 0.75,
        "phi_ext21": 10.8801,
        "ea21": 0.006,  # 0.6%
        "eext21": 0.009,  # 0.9%
        "GCI_fine21": 0.011,  # 1.1%
    },
    "oscillatory_velocity": {
        "N": (18000, 4500, 980),
        "r21": 2.0,
        "r32": 2.143,
        "phi": (6.0042, 5.9624, 6.0909),
        "p": 1.51,
        "phi_ext21": 6.0269,
        "ea21": 0.007,  # 0.7%
        "eext21": 0.004,  # 0.4%
        "GCI_fine21": 0.005,  # 0.5%
    },
}


__all__ = [
    "DEFAULT_FS",
    "representative_h",
    "gci",
    "CELIK_2008_TABLE1",
]
