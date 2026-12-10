"""Spot checks for 2.9.0 S2 exact-surface ForceFieldSpec."""

from __future__ import annotations

import numpy as np

from moju.monitor import BodySurface, ForceFieldSpec, ResidualEngine, audit


def test_accel_cylinder_unflagged_and_accurate():
    N, L, R, rho, a = 48, 2.0, 0.5, 1.0, 0.1
    x = np.linspace(-L, L, N)
    y = np.linspace(-L, L, N)
    hx = float(x[1] - x[0])
    X, Y = np.meshgrid(x, y, indexing="xy")
    r = np.sqrt(X**2 + Y**2)
    p = rho * (R**2) * a * X / np.maximum(r**2, 1e-30)
    p = np.where(r < R, np.nan, p)
    F_ref = np.array([-rho * np.pi * R**2 * a, 0.0])
    F_scale = 0.5 * rho * 1.0**2 * (2 * R)
    spec = ForceFieldSpec(
        bodies=[BodySurface("cyl", (0.0, 0.0), R)],
        force_ref=F_ref,
        force_scale=F_scale,
    )
    eng = ResidualEngine(laws=[], force_field_specs=[spec])
    row = audit(
        eng.log,
        last_residual_dict=eng.compute_residuals(
            {"x": x, "y": y, "hx": hx, "hy": hx, "p": p}, run_mode="eval", weighted_norms=False
        ),
    )["force_field_reports"][0]
    assert not row["flagged"]
    assert row["relative_mismatch"] < 0.01
    assert "surface_force" not in row


def test_defaults_no_force_field():
    eng = ResidualEngine(laws=[])
    assert eng.force_field_specs == []
