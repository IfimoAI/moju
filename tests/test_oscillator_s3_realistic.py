"""Spot checks for 2.9.0 S3 realism (Welch f0, windows). Full gates in eval script."""

from __future__ import annotations

import numpy as np

from moju.monitor import OscillatorSpec, ResidualEngine, audit, estimate_f0_welch


def test_welch_f0_near_true():
    dt = 1.0 / 256.0
    t = np.arange(1024) * dt
    f0 = 4.0
    y = 0.05 * np.sin(2 * np.pi * f0 * t)
    hat = estimate_f0_welch(y, dt)
    assert abs(hat - f0) / f0 < 0.05


def test_bandpass_does_not_take_true_f0():
    dt = 1.0 / 256.0
    t = np.arange(1024) * dt
    f0 = 4.0
    y = 0.05 * np.sin(2 * np.pi * f0 * t)
    ydot = np.gradient(y, dt)
    yddot = np.gradient(ydot, dt)
    md = np.pi / 4.0
    F = -1.2 * md * yddot - 0.8 * 1.0 * ydot
    # harmonics
    F = F + 0.1 * np.sin(4 * np.pi * f0 * t)
    spec = OscillatorSpec(
        y=y, F_fluid=F, rho=1.0, D=1.0, dt=dt, m=1.0, k=100.0, bandpass=True, name="h"
    )
    eng = ResidualEngine(laws=[], oscillator_specs=[spec])
    residuals = eng.compute_residuals({"y": y, "F": F, "ht": dt}, run_mode="eval", weighted_norms=False)
    row = audit(eng.log, last_residual_dict=residuals)["oscillator_reports"][0]
    assert row["bandpass"] is True
    assert row["f0_hat"] is not None and np.isfinite(row["f0_hat"])
    assert "f0_true" not in row


def test_default_path_still_identifies_multifreq():
    dt = 1.0 / 512.0
    t = np.arange(512) * dt
    y = 0.05 * np.sin(2 * np.pi * 3 * t) + 0.03 * np.sin(2 * np.pi * 7 * t)
    ydot = np.gradient(y, dt)
    yddot = np.gradient(ydot, dt)
    md = np.pi / 4.0
    Cm, Cv = 1.2, 0.8
    U = float(np.sqrt(np.mean(ydot**2)))
    F = -Cm * md * yddot - Cv * U * ydot
    spec = OscillatorSpec(y=y, F_fluid=F, rho=1.0, D=1.0, U=U, dt=dt, name="p")
    eng = ResidualEngine(laws=[], oscillator_specs=[spec])
    residuals = eng.compute_residuals({"y": y, "F": F, "ht": dt}, run_mode="eval", weighted_norms=False)
    row = audit(eng.log, last_residual_dict=residuals)["oscillator_reports"][0]
    assert row["identifiable"]
    assert abs(row["C_m"] - Cm) / Cm < 0.05
