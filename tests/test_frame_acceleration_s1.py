"""
Strakeline S1: moving-frame momentum term (plan §5.1 + amendment 3).

Primary seeds 2701–2730. Confirmation in scripts/eval_strakeline_s1.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from moju.monitor import ConservationSpec, FrameAccelerationSpec, ResidualEngine, audit
from moju.monitor.conservation import KAPPA, estimate_error_floor

SEEDS_PRIMARY = list(range(2701, 2731))
AMPLITUDES = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
NX, NT = 64, 32
SIGMAS = (1e-4, 1e-3)
COLORS = ("white", "pink")


def _seed_noise(seed: int, base: int = 2701) -> Tuple[str, float]:
    phase = (int(seed) - int(base)) % 4
    if phase == 0:
        return "white", 1e-4
    if phase == 1:
        return "white", 1e-3
    if phase == 2:
        return "pink", 1e-4
    return "pink", 1e-3


def _add_noise(arr: np.ndarray, seed: int, color: str, sigma_frac: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=float)
    rms = float(np.sqrt(np.mean(a**2))) or 1.0
    white = rng.normal(0.0, sigma_frac * rms, size=a.shape)
    if color == "white":
        return a + white
    pink = np.cumsum(white, axis=0)
    return a + pink * ((float(np.std(white)) or 1.0) / (float(np.std(pink)) or 1.0))


def _grids():
    x = np.linspace(0.0, 1.0, NX)
    t = np.linspace(0.0, 1.0, NT)
    hx = float(x[1] - x[0])
    ht = float(t[1] - t[0])
    return x, t, hx, ht


EPS_REF = 1e-2  # law/budget amplitude scale (max with estimated floor)


def _manufactured(amp_a: float, seed: int = 2701, *, noisy: bool = False) -> Dict[str, Any]:
    """
    Uniform-in-space body-frame field with u_t = -a_frame.
    a_frame(t) peaks at ``amp_a`` (sinusoid renormalized to the t-grid).

    Noisy twins: noise on ``u``, then recompute ``u_t`` and set ``a_frame = -u_t``
    so the body-frame identity remains admissible with the frame term on.
    """
    x, t, hx, ht = _grids()
    T, X = np.meshgrid(t, x, indexing="ij")
    omega = 2.0 * np.pi
    phase = np.sin(omega * t)
    peak = float(np.max(np.abs(phase))) or 1.0
    a_t = float(amp_a) * phase / peak
    a = np.broadcast_to(a_t[:, None], T.shape).copy()
    # u = ∫ -a dt with zero mean: (amp_a/peak)/ω * cos
    u = (float(amp_a) / peak / omega) * np.cos(omega * T)
    u_t = -a
    rho = np.ones_like(u)
    if noisy:
        color, sf = _seed_noise(seed)
        u = _add_noise(u, seed, color, sf)
        u_t = np.gradient(u, ht, axis=0)
        a = -u_t
        rho = _add_noise(rho, seed + 17, color, sf * 0.1)
        rho = np.clip(rho, 0.5, None)
    state: Dict[str, Any] = {
        "x": x,
        "t": t,
        "hx": hx,
        "ht": ht,
        "rho": rho,
        "u": u,
        "u_t": u_t,
        "momentum": rho * u,
        "momentum_flux": np.zeros_like(u),
        "a_frame": a,
    }
    return state


def _floor(state: Dict[str, Any]) -> float:
    info = estimate_error_floor(
        np.asarray(state["momentum"]),
        np.asarray(state["momentum_flux"]),
        None,
        None,
        hx=float(state["hx"]),
        hy=0.0,
        ht=float(state["ht"]),
        mask=np.ones_like(state["momentum"], dtype=bool),
    )
    return max(float(info["E_floor"]), float(EPS_REF))


def _a_from_mult(mult: float, e_floor: float) -> float:
    # Peak |a| = mult·E_floor (L=ρ=1). Discrete sin reaches the peak on the t-grid.
    return float(mult) * float(e_floor)


def _audit(state: Dict[str, Any], *, frame_on: bool):
    a = state["a_frame"]
    spec = FrameAccelerationSpec(
        a_frame=a,
        apply_to_conservation=bool(frame_on),
        apply_to_laws=bool(frame_on),
    )
    eng = ResidualEngine(
        laws=[],
        constants={"hx": float(state["hx"]), "ht": float(state["ht"])},
        conservation_specs=[ConservationSpec("momentum", "global")],
        frame_acceleration=spec,
    )
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    return report, residuals


def _budget_flagged(report: Dict[str, Any]) -> bool:
    budgets = report.get("conservation_budgets") or []
    return bool(budgets and budgets[0].get("flagged"))


def _law_flagged(residuals: Dict[str, Any], report: Dict[str, Any]) -> bool:
    laws = residuals.get("laws") or {}
    if "frame_momentum" not in laws:
        return False
    arr = np.asarray(laws["frame_momentum"], dtype=float)
    peak = float(np.max(np.abs(arr)))
    # Peak vs EPS_REF (same gauge as amplitude grid peak).
    return peak + 1e-9 >= float(KAPPA) * float(EPS_REF)


def test_s1c_defaults_no_frame():
    st = _manufactured(0.0, 2701)
    eng = ResidualEngine(laws=[], constants={"hx": st["hx"], "ht": st["ht"]})
    assert eng.frame_acceleration is None
    residuals = eng.compute_residuals(st, run_mode="eval", weighted_norms=False)
    assert "frame_momentum" not in (residuals.get("laws") or {})


@pytest.mark.parametrize("seed", SEEDS_PRIMARY[:8])
def test_s1b_far_frame_on_noisy(seed: int):
    st0 = _manufactured(0.0, seed)
    fl = _floor(st0)
    # moderate a with frame on should not false-alarm on budget
    st = _manufactured(_a_from_mult(1.0, fl), seed, noisy=True)
    report, residuals = _audit(st, frame_on=True)
    assert not _budget_flagged(report)
    assert not _law_flagged(residuals, report)


def test_s1a_detection_ge3_primary_subset():
    """Spot-check: ≥3× amp with frame off flags budget and law."""
    hits_b = []
    hits_l = []
    for seed in SEEDS_PRIMARY[:10]:
        st0 = _manufactured(0.0, seed)
        fl = max(_floor(st0), 1e-8)
        for mult in (3.0, 5.0, 10.0):
            st = _manufactured(_a_from_mult(mult, fl), seed)
            report, residuals = _audit(st, frame_on=False)
            hits_b.append(_budget_flagged(report))
            hits_l.append(_law_flagged(residuals, report))
    assert float(np.mean(hits_b)) >= 0.95
    assert float(np.mean(hits_l)) >= 0.95
