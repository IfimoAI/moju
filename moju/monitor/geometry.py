"""
Opt-in multi-body / curved-wall mask helpers (Moju 2.9.0 Item 3).

Defaults of BoundarySpec / ConservationSpec / FrameAccelerationSpec are unchanged;
callers build explicit masks and pass them through existing APIs.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[np.ndarray, Sequence[float]]


def _as_1d(a: ArrayLike) -> np.ndarray:
    return np.asarray(a, dtype=float).reshape(-1)


def circle_mask(
    x: ArrayLike,
    y: ArrayLike,
    center: Tuple[float, float],
    radius: float,
    *,
    band: Optional[float] = None,
) -> np.ndarray:
    """
    Boolean mask on the ``(y, x)`` mesh from 1-D coordinates.

    - ``band is None``: disk ``r <= radius`` (inclusive).
    - ``band`` set: annular wall shell ``|r - radius| <= band``.
    """
    xx = _as_1d(x)
    yy = _as_1d(y)
    X, Y = np.meshgrid(xx, yy, indexing="xy")
    cx, cy = float(center[0]), float(center[1])
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    rad = float(radius)
    if band is None:
        return r <= rad
    b = float(band)
    return np.abs(r - rad) <= b


def union_masks(*masks: np.ndarray) -> np.ndarray:
    """Logical OR of boolean masks (broadcasting not applied; shapes must match)."""
    if not masks:
        raise ValueError("union_masks requires at least one mask")
    out = np.asarray(masks[0], dtype=bool).copy()
    for m in masks[1:]:
        mb = np.asarray(m, dtype=bool)
        if mb.shape != out.shape:
            raise ValueError(f"mask shape mismatch {out.shape} vs {mb.shape}")
        out |= mb
    return out


def piggyback_pair(
    *,
    D: float,
    d_over_D: float = 0.25,
    G_over_D: float,
    origin: Tuple[float, float] = (0.0, 0.0),
    x: ArrayLike,
    y: ArrayLike,
    band: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Two rigidly connected circles (main + piggy) aligned on ``x``.

    Centres are separated by ``(D + d)/2 + G`` with ``d = d_over_D * D`` and
    ``G = G_over_D * D``. Returns per-body wall/disk masks plus geometry metadata.
    """
    D = float(D)
    d = float(d_over_D) * D
    G = float(G_over_D) * D
    ox, oy = float(origin[0]), float(origin[1])
    sep = 0.5 * (D + d) + G
    c_main = (ox - 0.5 * sep, oy)
    c_piggy = (ox + 0.5 * sep, oy)
    R_main = 0.5 * D
    R_piggy = 0.5 * d
    main = circle_mask(x, y, c_main, R_main, band=band)
    piggy = circle_mask(x, y, c_piggy, R_piggy, band=band)
    main_disk = circle_mask(x, y, c_main, R_main, band=None)
    piggy_disk = circle_mask(x, y, c_piggy, R_piggy, band=None)
    return {
        "main": main,
        "piggy": piggy,
        "union": union_masks(main, piggy),
        "main_disk": main_disk,
        "piggy_disk": piggy_disk,
        "union_disk": union_masks(main_disk, piggy_disk),
        "centers": {"main": c_main, "piggy": c_piggy},
        "radii": {"main": R_main, "piggy": R_piggy},
        "D": D,
        "d": d,
        "G": G,
        "G_over_D": float(G_over_D),
        "d_over_D": float(d_over_D),
        "separation": sep,
        "band": None if band is None else float(band),
    }


def bands_disjoint(masks: Mapping[str, np.ndarray], a: str = "main", b: str = "piggy") -> bool:
    """True iff wall masks ``a`` and ``b`` share no True cells."""
    ma = np.asarray(masks[a], dtype=bool)
    mb = np.asarray(masks[b], dtype=bool)
    return not bool(np.any(ma & mb))


def min_resolvable_gap(h: float, *, delta_over_h: float = 1.5) -> float:
    """
    Minimum centre-to-centre gap ``G`` for disjoint ``δ = delta_over_h · h`` wall bands
    between two circles (requires ``G > 2 δ``).
    """
    return 2.0 * float(delta_over_h) * float(h)


__all__ = [
    "circle_mask",
    "union_masks",
    "piggyback_pair",
    "bands_disjoint",
    "min_resolvable_gap",
]
