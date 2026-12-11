"""2.9.1 Item 1: batched evaluate must not silently drop side specs."""

from __future__ import annotations

import numpy as np
import pytest

from moju.monitor import (
    BodySurface,
    BoundarySpec,
    ConservationSpec,
    ForceFieldSpec,
    FrameAccelerationSpec,
    ResidualEngine,
    evaluate,
)
from moju.monitor.evaluate_batch import (
    attach_side_specs_host,
    engine_has_side_specs,
    engine_side_spec_summary,
)


def _fourier_candidates(n: int = 2):
    L, rho, cp, k = 0.02, 2700.0, 900.0, 200.0
    alpha = k / (rho * cp)
    out = []
    for i in range(n):
        x = np.linspace(0.0, L, 16)
        T_lap = np.ones_like(x) * (40.0 / L**2) * (1.0 + 0.01 * i)
        out.append(
            {
                "x": x,
                "T": 300.0 + 20.0 * (1.0 - x / L) ** 2,
                "T_t": alpha * T_lap,
                "T_laplacian": T_lap,
                "L": np.ones_like(x) * L,
                "k": np.ones_like(x) * k,
                "rho": np.ones_like(x) * rho,
                "cp": np.ones_like(x) * cp,
                "alpha": np.ones_like(x) * alpha,
            }
        )
    return out


def test_engine_side_spec_summary_detects_boundary():
    eng = ResidualEngine(
        laws=[],
        boundary_specs=[BoundarySpec(kind="dirichlet", segment="left", value=0.0, state_key="u")],
    )
    assert engine_has_side_specs(eng)
    assert engine_side_spec_summary(eng)["boundary_specs"] is True


def test_batched_boundary_matches_loop_and_is_present():
    x = np.linspace(0.0, 1.0, 16)
    u = np.sin(np.pi * x)[None, :].copy()
    u[..., 0] = 0.0
    state = {"x": x, "t": np.array([0.0]), "hx": float(x[1] - x[0]), "ht": 1.0, "u": u}
    bc = [BoundarySpec(kind="dirichlet", segment="left", value=0.0, state_key="u")]
    eng = ResidualEngine(laws=[], boundary_specs=bc, constants={"hx": float(x[1] - x[0]), "ht": 1.0})
    # Two identical candidates → batched path
    cands = [dict(state), dict(state)]
    batched = evaluate(eng, cands, weighted_norms=False)
    looped = evaluate(eng, cands, weighted_norms=False, evaluate_debug_loop=True)
    assert batched[0]["execution"] == "batched"
    assert looped[0]["execution"] == "loop"
    assert any(str(k).startswith("boundary_conditions/") for k in batched[0]["per_key"])
    assert batched[0].get("violation_locations") is not None or any(
        str(k).startswith("boundary_conditions/") for k in batched[0]["per_key"]
    )
    for a, b in zip(batched, looped):
        assert set(a["per_category"]) == set(b["per_category"])
        for cat in a["per_category"]:
            assert abs(float(a["per_category"][cat]) - float(b["per_category"][cat])) <= 1e-10
        assert abs(float(a["overall_admissibility_score"]) - float(b["overall_admissibility_score"])) <= 1e-10


def test_batched_force_field_reports_present():
    N, Ldom, R, rho_f, a = 32, 2.0, 0.5, 1.0, 0.1
    xx = np.linspace(-Ldom, Ldom, N)
    yy = np.linspace(-Ldom, Ldom, N)
    hx = float(xx[1] - xx[0])
    X, Y = np.meshgrid(xx, yy, indexing="xy")
    r = np.sqrt(X**2 + Y**2)
    p = np.where(r < R, np.nan, rho_f * (R**2) * a * X / np.maximum(r**2, 1e-30))
    F_ref = np.array([-rho_f * np.pi * R**2 * a, 0.0])
    F_scale = 0.5 * rho_f * 1.0**2 * (2 * R)
    spec = ForceFieldSpec(
        bodies=[BodySurface("cyl", (0.0, 0.0), R)],
        force_ref=F_ref,
        force_scale=F_scale,
    )
    eng = ResidualEngine(laws=[], force_field_specs=[spec])
    st = {"x": xx, "y": yy, "hx": hx, "hy": hx, "p": p}
    reports = evaluate(eng, [st, st], weighted_norms=False)
    assert reports[0]["execution"] == "batched"
    assert reports[0].get("force_field_reports")
    assert reports[1].get("force_field_reports")


def test_silent_omit_helper_raises_when_boundary_missing():
    eng = ResidualEngine(
        laws=[],
        boundary_specs=[BoundarySpec(kind="dirichlet", segment="left", value=0.0, state_key="u")],
    )
    residuals: dict = {"laws": {}}
    entry: dict = {"rms": {}, "r_max": {}, "scale": {}, "scale_source": {}}
    with pytest.raises(ValueError, match="BoundarySpec|silent omit|boundary"):
        # Empty state → attach fails or assert fires
        attach_side_specs_host(eng, {"x": np.linspace(0, 1, 8)}, residuals, entry)


def test_no_side_specs_still_batches():
    cands = _fourier_candidates(2)
    eng = ResidualEngine(
        laws=[{"name": "fourier_conduction"}],
        constants={
            "alpha": float(cands[0]["alpha"].reshape(-1)[0]),
            "fo": float(cands[0]["alpha"].reshape(-1)[0]),
            "L": 1.0,
            "t": 1.0,
        },
    )
    assert not engine_has_side_specs(eng)
    reports = evaluate(eng, cands, weighted_norms=False)
    assert reports[0]["execution"] == "batched"
