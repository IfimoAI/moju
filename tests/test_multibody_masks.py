"""
2.9.0 Item 3 — multi-body masks for rigidly connected piggyback pairs.

Helpers are opt-in; BoundarySpec / ConservationSpec / FrameAccelerationSpec
APIs are unchanged. Spot checks here; full dual-set gates in
scripts/eval_multibody_item3.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from moju.monitor import (
    BoundarySpec,
    ConservationSpec,
    FrameAccelerationSpec,
    ResidualEngine,
    audit,
    bands_disjoint,
    circle_mask,
    min_resolvable_gap,
    piggyback_pair,
    union_masks,
)
from moju.monitor.auditor import ADM_HIGH_THRESHOLD

D = 1.0
EPS_REF = 1e-2


def _domain(n: int = 64, g_over_d: float = 0.25):
    width = 1.75 + float(g_over_d) * D + 0.1
    half = 0.5 * width
    x = np.linspace(-half, half, n)
    y = np.linspace(-half, half, n)
    h = float(x[1] - x[0])
    return x, y, h


def _is_flagged(row) -> bool:
    level = row.get("admissibility_level")
    if level is not None and level != "High Admissibility":
        return True
    score = row.get("admissibility_score")
    if score is None:
        return False
    try:
        return float(score) < float(ADM_HIGH_THRESHOLD)
    except (TypeError, ValueError):
        return True


def test_circle_and_union_shapes():
    x, y, h = _domain(48, 0.25)
    m = circle_mask(x, y, (0.0, 0.0), 0.5, band=1.5 * h)
    assert m.shape == (48, 48)
    assert m.dtype == bool
    assert m.any() and not m.all()
    d = circle_mask(x, y, (0.0, 0.0), 0.5)
    assert d.sum() > m.sum()
    u = union_masks(m, m)
    assert np.array_equal(u, m)


def test_piggyback_disjoint_at_fine_gap():
    g = 0.25
    x, y, h = _domain(64, g)
    geo = piggyback_pair(D=D, G_over_D=g, x=x, y=y, band=1.5 * h)
    assert bands_disjoint(geo)
    assert geo["radii"]["piggy"] == pytest.approx(0.125)
    assert min_resolvable_gap(h) == pytest.approx(3.0 * h)


def test_noslip_localisation_main_injection():
    g = 0.25
    x, y, h = _domain(64, g)
    geo = piggyback_pair(D=D, G_over_D=g, x=x, y=y, band=1.5 * h)
    # Body-frame rest field
    u = np.zeros((8, y.size, x.size), dtype=float)
    amp = 5.0 * EPS_REF
    u[:, geo["main"]] = amp
    state = {"x": x, "y": y, "hx": h, "hy": h, "u": u}
    specs = [
        BoundarySpec("noslip", {"name": "main", "mask": geo["main"]}, 0.0, state_key="u"),
        BoundarySpec("noslip", {"name": "piggy", "mask": geo["piggy"]}, 0.0, state_key="u"),
    ]
    eng = ResidualEngine(laws=[], constants={"hx": h, "bc_eps_ref": EPS_REF}, boundary_specs=specs)
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    assert _is_flagged(report["per_key"]["boundary_conditions/main/noslip"])
    locs = report.get("violation_locations") or []
    assert any(loc.get("segment") == "main" for loc in locs)


def test_frame_shared_pair_cv():
    g = 0.25
    x, y, h = _domain(48, g)
    geo = piggyback_pair(D=D, G_over_D=g, x=x, y=y, band=1.5 * h)
    nt = 16
    t = np.linspace(0.0, 1.0, nt)
    ht = float(t[1] - t[0])
    a_t = 0.05 * np.sin(2.0 * np.pi * t)
    a = np.broadcast_to(a_t[:, None, None], (nt, y.size, x.size)).copy()
    u = np.zeros_like(a)
    # body-frame: u_t + a = 0 when frame on
    for it in range(nt):
                u[it] = -np.trapezoid(a_t[: it + 1], t[: it + 1]) if it else 0.0
    u_t = -a
    rho = np.ones_like(u)
    # CV enclosing the pair
    pad = int(max(2, 0.1 / h))
    ys, xs = np.where(geo["union_disk"])
    by0, by1 = int(ys.min()) - pad, int(ys.max()) + pad + 1
    bx0, bx1 = int(xs.min()) - pad, int(xs.max()) + pad + 1
    by0, bx0 = max(by0, 0), max(bx0, 0)
    by1, bx1 = min(by1, y.size), min(bx1, x.size)
    state = {
        "x": x,
        "y": y,
        "t": t,
        "hx": h,
        "hy": h,
        "ht": ht,
        "rho": rho,
        "u": u,
        "u_t": u_t,
        "momentum": rho * u,
        "momentum_flux": np.zeros_like(u),
        "momentum_flux_y": np.zeros_like(u),
        "a_frame": a,
    }
    vol = {"name": "pair_cv", "bounds_x": (bx0, bx1), "bounds_y": (by0, by1)}
    spec = FrameAccelerationSpec(a_frame=a, apply_to_conservation=True, apply_to_laws=True)
    eng = ResidualEngine(
        laws=[],
        constants={"hx": h, "hy": h, "ht": ht},
        conservation_specs=[ConservationSpec("momentum", vol)],
        frame_acceleration=spec,
    )
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    budgets = report.get("conservation_budgets") or []
    assert budgets, "expected a conservation budget row"
    assert not budgets[0].get("flagged")
