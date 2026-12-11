"""2.9.1 Item 3 — projection oscillator method."""

from __future__ import annotations

import numpy as np

from moju.monitor.oscillator import OscillatorSpec, estimate_f0_welch, evaluate_oscillator


def test_welch_recovers_tone():
    dt = 1.0 / 256.0
    t = np.arange(2048) * dt
    y = np.sin(2 * np.pi * 4.0 * t)
    assert abs(estimate_f0_welch(y, dt) - 4.0) < 0.02


def test_projection_recovers_cm_cv_with_harmonics():
    dt = 1.0 / 256.0
    t = np.arange(3072) * dt
    f0 = 4.0
    y = 0.05 * np.sin(2 * np.pi * f0 * t)
    ydot = np.gradient(y, dt)
    yddot = np.gradient(ydot, dt)
    md = np.pi / 4.0
    U = float(np.sqrt(np.mean(ydot**2)))
    F = -1.2 * md * yddot - 0.8 * U * ydot
    F = F + 0.2 * float(np.sqrt(np.mean(F**2))) * np.sin(4 * np.pi * f0 * t)
    row = evaluate_oscillator(
        {"ht": dt},
        [OscillatorSpec(y=y, F_fluid=F, U=U, dt=dt, m=1.0, k=100.0, method="projection")],
    )[0]
    assert row["identifiable"] is True
    assert abs(row["C_m"] - 1.2) < 1e-6
    assert abs(row["C_v"] - 0.8) < 1e-6
    assert row["window_source"] in ("detected", "fallback_last70")
    assert row.get("K_eff_Cm", 0) >= 2.0


def test_ls_default_unchanged_keys():
    dt = 1.0 / 64.0
    t = np.arange(512) * dt
    y = 0.05 * np.sin(2 * np.pi * 3.0 * t) + 0.03 * np.sin(2 * np.pi * 7.0 * t)
    ydot = np.gradient(y, dt)
    yddot = np.gradient(ydot, dt)
    md = np.pi / 4.0
    U = float(np.sqrt(np.mean(ydot**2)))
    F = -1.2 * md * yddot - 0.8 * U * ydot
    r0 = evaluate_oscillator(
        {"ht": dt},
        [OscillatorSpec(y=y, F_fluid=F, U=U, dt=dt, m=1.0, k=100.0)],
    )[0]
    r1 = evaluate_oscillator(
        {"ht": dt},
        [OscillatorSpec(y=y, F_fluid=F, U=U, dt=dt, m=1.0, k=100.0, method="ls")],
    )[0]
    assert r0["identifiable"] == r1["identifiable"]
    assert r0["C_m"] == r1["C_m"] and r0["C_v"] == r1["C_v"]
    assert "method" not in r0  # LS path does not inject new keys


def test_transient_detection_or_fallback():
    dt = 1.0 / 256.0
    t = np.arange(3072) * dt
    r = 0.30
    ramp = np.clip(t / max(r * t[-1], 1e-12), 0.0, 1.0)
    y = 0.05 * ramp * np.sin(2 * np.pi * 4.0 * t)
    ydot = np.gradient(y, dt)
    yddot = np.gradient(ydot, dt)
    md = np.pi / 4.0
    U = float(np.sqrt(np.mean(ydot**2)))
    F = -1.2 * md * yddot - 0.8 * U * ydot
    row = evaluate_oscillator(
        {"ht": dt},
        [OscillatorSpec(y=y, F_fluid=F, U=U, dt=dt, m=1.0, k=100.0, method="projection")],
    )[0]
    assert row["identifiable"] is True
    assert row["window_source"] in ("detected", "fallback_last70")
    assert abs(row["C_m"] - 1.2) < 1e-3
