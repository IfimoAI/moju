"""
Opt-in oscillator law with implied added-mass / damping (Strakeline S3).

Fluid force model (per unit length):
  F_fluid = -C_m · m_d · ÿ - C_v · (ρ D U) · ẏ + residual
  m_d = ρ π D² / 4
  C_v normalisation: ``rho_D_U`` (dimensionless).

2.9.0 realism (opt-in; defaults preserve 2.8.0 behaviour):
  - ``bandpass=True/"auto"``: estimate f0 from Welch peak of y (no true f0 input)
  - ``window="steady"|"sliding"`` / ``t_range``: analysis windows
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np

ETA_ATT = 0.10
TAU = 1e-12
# Stokes–Wang small-KC validity (stated)
SW_KC_MAX = 0.2
SW_BETA_RANGE = (10.0, 1000.0)
BANDPASS_REL_DEFAULT = 0.30


@dataclass
class OscillatorSpec:
    y: Any
    F_fluid: Any
    m: Optional[float] = None
    c: Optional[float] = None
    k: Optional[float] = None
    rho: float = 1.0
    D: float = 1.0
    U: Optional[float] = None
    dt: Optional[float] = None
    imply_added: bool = True
    bandpass: Union[bool, str, None] = None
    bandpass_rel: float = BANDPASS_REL_DEFAULT
    t_range: Optional[Tuple[float, float]] = None
    window: str = "full"  # full | steady | sliding
    n_windows: int = 5
    name: str = "oscillator"


def _deriv(y: np.ndarray, dt: float) -> np.ndarray:
    return np.gradient(y, dt, axis=0)


def _col_noise_rms(col: np.ndarray) -> float:
    """Second-difference white-noise RMS proxy (Var(Δ²)≈6σ²); also catches FD jitter."""
    if col.size < 4:
        return 0.0
    d2 = np.diff(col, n=2)
    return float(np.std(d2) / np.sqrt(6.0))


def _window_ls(
    yddot: np.ndarray,
    ydot: np.ndarray,
    F: np.ndarray,
    md: float,
    rho_DU: float,
) -> Tuple[float, float, float, float, bool, str]:
    """
    LS: F = -C_m md ÿ - C_v (ρDU) ẏ.
    Returns C_m, C_v, half_Cm, half_Cv, identifiable, reason.
    """
    X1 = (-md * yddot).reshape(-1, 1)
    X2 = (-rho_DU * ydot).reshape(-1, 1)
    X = np.concatenate([X1, X2], axis=1)
    Y = F.reshape(-1)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(Y)
    X, Y = X[ok], Y[ok]
    if X.shape[0] < 4:
        return np.nan, np.nan, np.nan, np.nan, False, "too_few_samples"
    # Design-matrix SNR / EIV gate on columns
    sig = []
    col_noise = []
    for j in range(2):
        col = X[:, j]
        noise = _col_noise_rms(col)
        col_noise.append(noise)
        power = float(np.mean(col**2))
        lam = max(power - noise**2, 0.0) / max(power, TAU)
        sig.append(1.0 - lam)
    if max(sig) > ETA_ATT:
        return np.nan, np.nan, np.nan, np.nan, False, "eiv_snr"
    try:
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan, np.nan, False, "ls_failed"
    Cm, Cv = float(coef[0]), float(coef[1])
    resid = Y - X @ coef
    rms = float(np.sqrt(np.mean(resid**2)))
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = rms * np.sqrt(np.maximum(np.diag(xtx_inv), 0.0))
    # EIV SE: relative column noise × |β_j|
    eiv = np.array(
        [
            abs(coef[j]) * (col_noise[j] / max(float(np.sqrt(np.mean(X[:, j] ** 2))), TAU))
            for j in range(2)
        ],
        dtype=float,
    )
    # 90% half-widths: residual SE ⊕ EIV ⊕ float/FD floor
    floor = 1e-10 * np.array([1.0 + abs(Cm), 1.0 + abs(Cv)])
    h = 1.645 * np.sqrt(se**2 + eiv**2) + floor
    return Cm, Cv, float(h[0]), float(h[1]), True, "ok"


def estimate_f0_welch(y: np.ndarray, dt: float) -> float:
    """
    Response frequency from Welch spectrum of ``y`` with parabolic peak refinement.

    Registered (amendment 2a): segment length min(256, N//4), Hann, 50% overlap.
    """
    from scipy.signal import welch

    y = np.asarray(y, dtype=float).reshape(-1)
    n = int(y.size)
    if n < 16 or dt <= 0.0:
        return float("nan")
    nperseg = int(min(256, max(16, n // 4)))
    noverlap = nperseg // 2
    freqs, pxx = welch(
        y - np.mean(y),
        fs=1.0 / float(dt),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
    )
    if freqs.size < 3:
        return float("nan")
    # ignore DC bin
    k0 = 1 + int(np.argmax(pxx[1:]))
    if k0 <= 0 or k0 >= freqs.size - 1:
        return float(freqs[k0])
    # parabolic refinement on log-power
    a = float(np.log(max(pxx[k0 - 1], TAU)))
    b = float(np.log(max(pxx[k0], TAU)))
    c = float(np.log(max(pxx[k0 + 1], TAU)))
    denom = a - 2.0 * b + c
    if abs(denom) < TAU:
        return float(freqs[k0])
    delta = 0.5 * (a - c) / denom
    delta = float(np.clip(delta, -1.0, 1.0))
    df = float(freqs[1] - freqs[0])
    return float(freqs[k0] + delta * df)


def _bandpass_zero_phase(sig: np.ndarray, dt: float, f_lo: float, f_hi: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt

    fs = 1.0 / float(dt)
    nyq = 0.5 * fs
    lo = max(float(f_lo) / nyq, 1e-6)
    hi = min(float(f_hi) / nyq, 0.999)
    if not (0.0 < lo < hi < 1.0):
        return np.asarray(sig, dtype=float)
    b, a = butter(2, [lo, hi], btype="band")
    return filtfilt(b, a, np.asarray(sig, dtype=float))


def _apply_time_window(
    y: np.ndarray,
    F: np.ndarray,
    dt: float,
    *,
    window: str,
    t_range: Optional[Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float).reshape(-1)
    F = np.asarray(F, dtype=float).reshape(-1)
    n = y.size
    t = np.arange(n, dtype=float) * float(dt)
    if t_range is not None:
        t0, t1 = float(t_range[0]), float(t_range[1])
        m = (t >= t0) & (t <= t1)
        return y[m], F[m]
    w = str(window or "full").lower()
    if w == "steady":
        # registered default: last 70%
        i0 = int(0.30 * n)
        return y[i0:], F[i0:]
    return y, F


def _sliding_fits(
    y: np.ndarray,
    F: np.ndarray,
    dt: float,
    md: float,
    rho_DU: float,
    n_windows: int,
) -> Tuple[float, float, float, float, bool, str]:
    n = int(y.size)
    nw = max(int(n_windows), 2)
    # overlapping halves
    win = max(n // nw, 8)
    Cms, Cvs, hCms, hCvs = [], [], [], []
    for i in range(nw):
        a = int(i * (n - win) / max(nw - 1, 1))
        b = min(a + win, n)
        if b - a < 8:
            continue
        yy = y[a:b]
        FF = F[a:b]
        ydot = _deriv(yy, dt)
        yddot = _deriv(ydot, dt)
        Cm, Cv, hCm, hCv, ok, reason = _window_ls(yddot, ydot, FF, md, rho_DU)
        if ok:
            Cms.append(Cm)
            Cvs.append(Cv)
            hCms.append(hCm)
            hCvs.append(hCv)
    if not Cms:
        return np.nan, np.nan, np.nan, np.nan, False, "sliding_no_window"
    return (
        float(np.median(Cms)),
        float(np.median(Cvs)),
        float(np.median(hCms)),
        float(np.median(hCvs)),
        True,
        "ok",
    )


def evaluate_oscillator(
    state: Mapping[str, Any],
    specs: Sequence[OscillatorSpec],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        y = np.asarray(spec.y if not isinstance(spec.y, str) else state[spec.y], dtype=float)
        F = np.asarray(
            spec.F_fluid if not isinstance(spec.F_fluid, str) else state[spec.F_fluid],
            dtype=float,
        )
        dt = float(spec.dt or state.get("ht") or state.get("dt") or 1.0)

        f0_hat = None
        bp = spec.bandpass
        use_bp = bp is True or (isinstance(bp, str) and bp.lower() in ("auto", "true", "on"))
        if use_bp:
            f0_hat = estimate_f0_welch(y, dt)
            if np.isfinite(f0_hat) and f0_hat > 0.0:
                rel = float(spec.bandpass_rel)
                f_lo = max((1.0 - rel) * f0_hat, 0.0)
                f_hi = (1.0 + rel) * f0_hat
                y = _bandpass_zero_phase(y, dt, f_lo, f_hi)
                F = _bandpass_zero_phase(F, dt, f_lo, f_hi)

        y, F = _apply_time_window(
            y, F, dt, window=str(spec.window), t_range=spec.t_range
        )

        ydot = _deriv(y, dt)
        yddot = _deriv(ydot, dt)
        rho, D = float(spec.rho), float(spec.D)
        md = rho * np.pi * D**2 / 4.0
        U = float(spec.U) if spec.U is not None else float(np.sqrt(np.mean(ydot**2)) or 1.0)
        rho_DU = rho * D * U

        # Identifiability: single-frequency without (m,k) → NI for Cm
        # Detect single frequency via spectral peak dominance
        sig = y - np.mean(y)
        spec_amp = np.abs(np.fft.rfft(sig))
        single_freq = False
        if spec_amp.size >= 3:
            peak = float(np.max(spec_amp[1:]))
            total = float(np.sum(spec_amp[1:])) + TAU
            single_freq = peak / total > 0.85
        known_mk = spec.m is not None and spec.k is not None
        motion_small = float(np.sqrt(np.mean(y**2))) < 1e-6

        row: Dict[str, Any] = {
            "name": spec.name,
            "C_v_norm": "rho_D_U",
            "U_scale": U,
            "m_d": md,
            "single_frequency": single_freq,
            "known_m_k": known_mk,
            "f0_hat": f0_hat,
            "window": str(spec.window),
            "bandpass": bool(use_bp),
        }

        if motion_small:
            row.update(
                {
                    "identifiable": False,
                    "identifiability_reason": "low_motion",
                    "C_m": np.nan,
                    "C_v": np.nan,
                    "verdict": "not_identifiable",
                }
            )
            rows.append(row)
            continue

        if single_freq and not known_mk:
            row.update(
                {
                    "identifiable": False,
                    "identifiability_reason": "single_freq_needs_m_k",
                    "C_m": np.nan,
                    "C_v": np.nan,
                    "verdict": "not_identifiable",
                }
            )
            rows.append(row)
            continue

        if not spec.imply_added:
            row.update({"identifiable": False, "identifiability_reason": "imply_disabled", "verdict": "skipped"})
            rows.append(row)
            continue

        if str(spec.window).lower() == "sliding":
            Cm, Cv, hCm, hCv, ok, reason = _sliding_fits(
                y, F, dt, md, rho_DU, int(spec.n_windows)
            )
        else:
            Cm, Cv, hCm, hCv, ok, reason = _window_ls(yddot, ydot, F, md, rho_DU)
        row.update(
            {
                "identifiable": ok,
                "identifiability_reason": reason,
                "C_m": Cm,
                "C_v": Cv,
                "error_half_width_Cm": hCm,
                "error_half_width_Cv": hCv,
                "verdict": "ok" if ok else "not_identifiable",
            }
        )
        rows.append(row)
    return rows


def stokes_wang_coefficients(KC: float, beta: float) -> Dict[str, Any]:
    """
    Linear Stokes–Wang oscillating-cylinder coefficients (small KC).
    Returns status outside validity rather than failing.
    """
    if KC > SW_KC_MAX or not (SW_BETA_RANGE[0] <= beta <= SW_BETA_RANGE[1]):
        return {
            "status": "outside_validity_range",
            "KC": KC,
            "beta": beta,
            "KC_max": SW_KC_MAX,
            "beta_range": SW_BETA_RANGE,
        }
    # Leading-order Stokes shear-wave result (public textbook form):
    # C_m ≈ 1 + 4/sqrt(π β), C_v ≈ 4/sqrt(π β)   (order-of-magnitude Stokes)
    inv = 4.0 / np.sqrt(np.pi * beta)
    return {
        "status": "ok",
        "KC": KC,
        "beta": beta,
        "C_m": 1.0 + inv,
        "C_v": inv,
    }


def attach_oscillator_residuals(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    oscillator_specs: Sequence[Any],
) -> List[Dict[str, Any]]:
    specs = [s if isinstance(s, OscillatorSpec) else OscillatorSpec(**dict(s)) for s in oscillator_specs]
    rows = evaluate_oscillator(state, specs)
    bucket = residuals.setdefault("oscillator", {})
    for row in rows:
        # residual placeholder: 0 if NI else scaled half-width proxy
        if not row.get("identifiable"):
            bucket[row["name"]] = np.asarray([0.0], dtype=float)
        else:
            bucket[row["name"]] = np.asarray(
                [float(row.get("error_half_width_Cm") or 0.0)], dtype=float
            )
        row["residual_key"] = f"oscillator/{row['name']}"
    return rows


__all__ = [
    "OscillatorSpec",
    "ETA_ATT",
    "SW_KC_MAX",
    "SW_BETA_RANGE",
    "BANDPASS_REL_DEFAULT",
    "estimate_f0_welch",
    "evaluate_oscillator",
    "stokes_wang_coefficients",
    "attach_oscillator_residuals",
]
