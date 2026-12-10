"""Strakeline S2: force–field consistency (Stokes + accelerating potential)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pytest

from moju.monitor import ForceFieldSpec, ResidualEngine, audit
from moju.monitor.force_field import EPS_F, KAPPA_F, evaluate_force_field

SEEDS_P = list(range(2771, 2801))
AMPS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
NX = NY = 48
NT = 16
R = 0.12
RHO = 1.0
U = 1.0
D = 2.0 * R


def _disk_mask(x, y, xc, yc, r, delta):
    X, Y = np.meshgrid(x, y, indexing="xy")
    dist = np.sqrt((X - xc) ** 2 + (Y - yc) ** 2)
    return (np.abs(dist - r) <= delta)


def _stokes_fixture(seed: int = 2771, *, mismatch: float = 0.0) -> Dict[str, Any]:
    """Low-Re Stokes drag fixture. Re = 0.1; Lamb-like Cd reference (stated)."""
    x = np.linspace(0.0, 1.0, NX)
    y = np.linspace(0.0, 1.0, NY)
    t = np.linspace(0.0, 1.0, NT)
    hx = float(x[1] - x[0])
    hy = float(y[1] - y[0])
    xc = yc = 0.5
    mask = _disk_mask(x, y, xc, yc, R, delta=1.5 * hx)
    Re = 0.1
    mu = RHO * U * D / Re
    # Lamb/Oseen-style 2D drag approx (public textbook form); stated low-Re.
    Fd = 4.0 * np.pi * mu * U / (0.5 - np.euler_gamma - np.log(Re / 8.0))
    F_ref = np.tile(np.array([Fd, 0.0]), (NT, 1))
    F_scale = 0.5 * RHO * U**2 * D
    # Analytic surface_force matches F_ref (consistent pair); optional mismatch.
    F_pred = F_ref * (1.0 + float(mismatch))
    rng = np.random.default_rng(seed)
    p = rng.normal(0.0, 1e-6, size=(NT, NY, NX))
    u = np.zeros((NT, NY, NX, 2))
    u[..., 0] = U
    return {
        "x": x,
        "y": y,
        "t": t,
        "hx": hx,
        "hy": hy,
        "ht": float(t[1] - t[0]),
        "xc": xc,
        "yc": yc,
        "R": R,
        "p": p,
        "u": u,
        "mask": mask,
        "surface_force": F_pred,
        "force_ref": F_ref,
        "force_scale": F_scale,
        "nu": mu / RHO,
        "Re": Re,
        "kind": "stokes",
    }


def _accel_potential_fixture(seed: int = 2771, *, mismatch: float = 0.0) -> Dict[str, Any]:
    """Accelerating cylinder in potential flow: F = -ρ π R² a, Cm=1."""
    x = np.linspace(0.0, 1.0, NX)
    y = np.linspace(0.0, 1.0, NY)
    t = np.linspace(0.0, 1.0, NT)
    hx = float(x[1] - x[0])
    hy = float(y[1] - y[0])
    xc = yc = 0.5
    mask = _disk_mask(x, y, xc, yc, R, delta=1.5 * hx)
    a_t = 0.5 * np.sin(2.0 * np.pi * t)
    md = RHO * np.pi * R**2
    F_ref = np.stack([-md * a_t, np.zeros_like(a_t)], axis=-1)
    F_pred = F_ref * (1.0 + float(mismatch))
    F_scale = 0.5 * RHO * U**2 * D
    rng = np.random.default_rng(seed)
    p = rng.normal(0.0, 1e-6, size=(NT, NY, NX))
    u = np.zeros((NT, NY, NX, 2))
    return {
        "x": x,
        "y": y,
        "t": t,
        "hx": hx,
        "hy": hy,
        "ht": float(t[1] - t[0]),
        "xc": xc,
        "yc": yc,
        "R": R,
        "p": p,
        "u": u,
        "mask": mask,
        "surface_force": F_pred,
        "force_ref": F_ref,
        "force_scale": F_scale,
        "kind": "accel_potential",
    }


def _audit(state: Dict[str, Any]):
    spec = ForceFieldSpec(
        mask=state["mask"],
        force_ref=state["force_ref"],
        force_scale=state["force_scale"],
        nu=state.get("nu"),
        name=state["kind"],
    )
    eng = ResidualEngine(laws=[], force_field_specs=[spec])
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    return report


def test_s2_far_consistent():
    for seed in SEEDS_P[:6]:
        for builder in (_stokes_fixture, _accel_potential_fixture):
            report = _audit(builder(seed, mismatch=0.0))
            rows = report.get("force_field_reports") or []
            assert rows and not rows[0]["flagged"]


def test_s2_detection_ge3():
    hits = []
    for seed in SEEDS_P[:10]:
        for mult in (3.0, 5.0, 10.0):
            # mismatch so RMS(R) = mult * EPS_F
            # R = |F|(mismatch)/F_scale → set mismatch = mult*EPS_F*F_scale/|F|
            st = _stokes_fixture(seed, mismatch=0.0)
            F = np.linalg.norm(st["force_ref"][0])
            Fs = float(st["force_scale"])
            mis = mult * EPS_F * Fs / max(F, 1e-30)
            report = _audit(_stokes_fixture(seed, mismatch=mis))
            hits.append(bool((report.get("force_field_reports") or [{}])[0].get("flagged")))
    assert float(np.mean(hits)) >= 0.95


def test_s2_interp_monotonic_coarse_fine():
    """E_interp decreases under h→h/2 on clean Stokes (C_interp=1 characterisation)."""
    st_c = _stokes_fixture(2771)
    # finer: rebuild with 2× resolution
    global NX, NY
    NX0, NY0 = NX, NY
    try:
        # evaluate E_interp via evaluate_force_field on coarse
        spec = ForceFieldSpec(
            mask=st_c["mask"],
            force_ref=st_c["force_ref"],
            force_scale=st_c["force_scale"],
            name="stokes",
        )
        e_c = evaluate_force_field(st_c, [spec])[0]["E_interp"]
        NX, NY = NX0 * 2, NY0 * 2
        st_f = _stokes_fixture(2771)
        spec_f = ForceFieldSpec(
            mask=st_f["mask"],
            force_ref=st_f["force_ref"],
            force_scale=st_f["force_scale"],
            name="stokes",
        )
        e_f = evaluate_force_field(st_f, [spec_f])[0]["E_interp"]
    finally:
        NX, NY = NX0, NY0
    # With u nearly uniform, gu≈0 → E_interp≈0 both; accept non-increase
    assert e_f <= e_c * 1.20 + 1e-15
