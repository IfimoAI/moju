"""
Opt-in oscillator law with implied added-mass / damping (Strakeline S3).

Fluid force model (per unit length):
  F_fluid = -C_m · m_d · ÿ - C_v · (ρ D U) · ẏ + residual
  m_d = ρ π D² / 4
  C_v normalisation: ``rho_D_U`` (dimensionless).

``OscillatorSpec.method``:
  - ``"ls"`` (default) — full-record least squares (2.9.0 behaviour; bit-identical).
  - ``"projection"`` — Welch ``f̂0``, data-driven steady window, single-frequency
    projection, Student-t block half-widths (2.9.1 Item 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np

ETA_ATT = 0.10
TAU = 1e-12
# Stokes–Wang small-KC validity (stated)
SW_KC_MAX = 0.2
SW_BETA_RANGE = (10.0, 1000.0)
# Projection steady-window / uncertainty (registered 2.9.1)
STEADY_PERIODS_PER_BLOCK = 5
STEADY_AMP_TOL = 0.02
STEADY_MIN_BLOCKS = 4
FALLBACK_LAST_FRAC = 0.70
DEFAULT_N_BLOCKS = 8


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
    method: str = "ls"  # "ls" | "projection"
    t_range: Optional[Tuple[float, float]] = None
    n_blocks: int = DEFAULT_N_BLOCKS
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

    Segment length ``min(256, ⌊N/4⌋)``, Hann, 50% overlap (registered).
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
    k0 = 1 + int(np.argmax(pxx[1:]))
    if k0 <= 0 or k0 >= freqs.size - 1:
        return float(freqs[k0])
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


def _student_t_ppf_095(df: float) -> float:
    """Two-sided 90% → one-sided 95% Student-t quantile."""
    from scipy.stats import t as student_t

    df_u = float(max(df, 1.0))
    return float(student_t.ppf(0.95, df_u))


def _lag1_corr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size < 3:
        return 0.0
    a = x[:-1]
    b = x[1:]
    if float(np.std(a)) < TAU or float(np.std(b)) < TAU:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _keff(K: int, rho1: float) -> float:
    rho = float(np.clip(rho1, -0.99, 0.99))
    raw = float(K) * (1.0 - rho) / (1.0 + rho)
    return float(np.clip(raw, 2.0, float(K)))


def _project_cm_cv(
    yddot: np.ndarray,
    ydot: np.ndarray,
    F: np.ndarray,
    t: np.ndarray,
    f0: float,
    md: float,
    rho_DU: float,
) -> Tuple[float, float, bool, str]:
    """Single-frequency Morison projection at ``f0`` on the supplied window."""
    if not np.isfinite(f0) or f0 <= 0.0:
        return np.nan, np.nan, False, "bad_f0"
    w = 2.0 * np.pi * float(f0)
    c = np.cos(w * t)
    s = np.sin(w * t)
    G = np.array(
        [
            [-md * float(np.dot(yddot, c)), -rho_DU * float(np.dot(ydot, c))],
            [-md * float(np.dot(yddot, s)), -rho_DU * float(np.dot(ydot, s))],
        ],
        dtype=float,
    )
    b = np.array([float(np.dot(F, c)), float(np.dot(F, s))], dtype=float)
    if not (np.isfinite(G).all() and np.isfinite(b).all()):
        return np.nan, np.nan, False, "projection_nonfinite"
    try:
        cond = float(np.linalg.cond(G))
        if not np.isfinite(cond) or cond > 1e12:
            return np.nan, np.nan, False, "projection_ill_conditioned"
        coef = np.linalg.solve(G, b)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, False, "projection_failed"
    return float(coef[0]), float(coef[1]), True, "ok"


def _detect_steady_window(
    y: np.ndarray,
    dt: float,
    f0: float,
) -> Tuple[int, int, str, Optional[str]]:
    """
    Return ``(i0, i1, window_source, ni_reason)``.

    Blocks of ``5 / f̂0`` samples; start at first block after which successive
    peak amplitudes change by ≤ 2% for the remainder. Fallback: last 70%.
    Fewer than 4 remaining five-period blocks → NI.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    n = int(y.size)
    nb = int(max(round(STEADY_PERIODS_PER_BLOCK / (float(f0) * float(dt))), 8))
    n_blocks = n // nb
    if n_blocks < STEADY_MIN_BLOCKS:
        i0 = int(round((1.0 - FALLBACK_LAST_FRAC) * n))
        n_remain = (n - i0) // nb
        if n_remain < STEADY_MIN_BLOCKS:
            return 0, n, "fallback_last70", "too_few_steady_blocks"
        return i0, n, "fallback_last70", None

    amps: List[float] = []
    for i in range(n_blocks):
        seg = y[i * nb : (i + 1) * nb]
        seg = seg - float(np.mean(seg))
        amps.append(0.5 * float(np.max(seg) - np.min(seg)))

    start_block: Optional[int] = None
    for j in range(max(n_blocks - 1, 0)):
        ok = True
        for k in range(j, n_blocks - 1):
            den = max(amps[k], amps[k + 1], 1e-30)
            if abs(amps[k + 1] - amps[k]) / den > STEADY_AMP_TOL:
                ok = False
                break
        if ok:
            start_block = j
            break

    if start_block is None:
        i0 = int(round((1.0 - FALLBACK_LAST_FRAC) * n))
        source = "fallback_last70"
    else:
        i0 = int(start_block * nb)
        source = "detected"

    n_remain = (n - i0) // nb
    if n_remain < STEADY_MIN_BLOCKS:
        return i0, n, source, "too_few_steady_blocks"
    return i0, n, source, None


def _block_student_halfwidths(
    block_Cm: np.ndarray,
    block_Cv: np.ndarray,
) -> Tuple[float, float, float, float, float, float]:
    """
    Return mean_Cm, mean_Cv, h_Cm, h_Cv, K_eff_Cm, K_eff_Cv.

    SE uses ``s / sqrt(K_eff)``; half-width uses Student-t 0.95 quantile with
    ``(K_eff − 1)`` degrees of freedom.
    """
    Cm_a = np.asarray(block_Cm, dtype=float)
    Cv_a = np.asarray(block_Cv, dtype=float)
    K = int(Cm_a.size)
    mean_Cm = float(np.mean(Cm_a))
    mean_Cv = float(np.mean(Cv_a))
    if K < 2:
        return mean_Cm, mean_Cv, float("nan"), float("nan"), float(K), float(K)

    def _one(vals: np.ndarray, mean: float) -> Tuple[float, float]:
        rho = _lag1_corr(vals)
        ke = _keff(K, rho)
        s = float(np.std(vals, ddof=1))
        se = s / np.sqrt(ke)
        h = _student_t_ppf_095(ke - 1.0) * se
        floor = 1e-10 * (1.0 + abs(mean))
        return float(h + floor), float(ke)

    hCm, keCm = _one(Cm_a, mean_Cm)
    hCv, keCv = _one(Cv_a, mean_Cv)
    return mean_Cm, mean_Cv, hCm, hCv, keCm, keCv


def _evaluate_projection(
    y: np.ndarray,
    F: np.ndarray,
    dt: float,
    md: float,
    rho_DU: float,
    *,
    t_range: Optional[Tuple[float, float]],
    n_blocks: int,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=float).reshape(-1)
    F = np.asarray(F, dtype=float).reshape(-1)
    n = int(y.size)
    t_full = np.arange(n, dtype=float) * float(dt)

    f0 = estimate_f0_welch(y, dt)
    if not np.isfinite(f0) or f0 <= 0.0:
        return {
            "identifiable": False,
            "identifiability_reason": "welch_f0_failed",
            "C_m": np.nan,
            "C_v": np.nan,
            "verdict": "not_identifiable",
            "method": "projection",
            "f0_hat": f0,
        }

    if t_range is not None:
        t0, t1 = float(t_range[0]), float(t_range[1])
        mask = (t_full >= t0) & (t_full <= t1)
        i0 = int(np.argmax(mask)) if mask.any() else 0
        i1 = int(n - np.argmax(mask[::-1])) if mask.any() else n
        window_source = "user"
        nb = int(max(round(STEADY_PERIODS_PER_BLOCK / (float(f0) * float(dt))), 8))
        if ((i1 - i0) // nb) < STEADY_MIN_BLOCKS:
            return {
                "identifiable": False,
                "identifiability_reason": "too_few_steady_blocks",
                "C_m": np.nan,
                "C_v": np.nan,
                "verdict": "not_identifiable",
                "method": "projection",
                "f0_hat": float(f0),
                "window_source": window_source,
                "t_range_used": (float(t_full[i0]), float(t_full[min(i1, n) - 1])),
            }
    else:
        i0, i1, window_source, ni = _detect_steady_window(y, dt, f0)
        if ni is not None:
            return {
                "identifiable": False,
                "identifiability_reason": ni,
                "C_m": np.nan,
                "C_v": np.nan,
                "verdict": "not_identifiable",
                "method": "projection",
                "f0_hat": float(f0),
                "window_source": window_source,
            }

    # Derivatives on the full record, then slice (avoids new edge artifacts).
    ydot_full = _deriv(y, dt)
    yddot_full = _deriv(ydot_full, dt)
    ydot = ydot_full[i0:i1]
    yddot = yddot_full[i0:i1]
    Fw = F[i0:i1]
    tw = t_full[i0:i1]
    n_win = int(tw.size)
    if n_win < 16:
        return {
            "identifiable": False,
            "identifiability_reason": "too_few_samples",
            "C_m": np.nan,
            "C_v": np.nan,
            "verdict": "not_identifiable",
            "method": "projection",
            "f0_hat": float(f0),
            "window_source": window_source,
        }

    min_len = max(16, n_win // 16)
    K = int(min(max(int(n_blocks), 2), n_win // min_len))
    if K < 2:
        return {
            "identifiable": False,
            "identifiability_reason": "too_few_blocks",
            "C_m": np.nan,
            "C_v": np.nan,
            "verdict": "not_identifiable",
            "method": "projection",
            "f0_hat": float(f0),
            "window_source": window_source,
        }

    block_len = n_win // K
    Cms: List[float] = []
    Cvs: List[float] = []
    for k in range(K):
        a = k * block_len
        b = (k + 1) * block_len if k < K - 1 else n_win
        Cm_k, Cv_k, ok, reason = _project_cm_cv(
            yddot[a:b], ydot[a:b], Fw[a:b], tw[a:b], f0, md, rho_DU
        )
        if not ok:
            return {
                "identifiable": False,
                "identifiability_reason": reason,
                "C_m": np.nan,
                "C_v": np.nan,
                "verdict": "not_identifiable",
                "method": "projection",
                "f0_hat": float(f0),
                "window_source": window_source,
                "K": K,
            }
        Cms.append(Cm_k)
        Cvs.append(Cv_k)

    mean_Cm, mean_Cv, hCm, hCv, keCm, keCv = _block_student_halfwidths(
        np.asarray(Cms), np.asarray(Cvs)
    )
    return {
        "identifiable": True,
        "identifiability_reason": "ok",
        "C_m": mean_Cm,
        "C_v": mean_Cv,
        "error_half_width_Cm": hCm,
        "error_half_width_Cv": hCv,
        "verdict": "ok",
        "method": "projection",
        "f0_hat": float(f0),
        "window_source": window_source,
        "t_range_used": (float(tw[0]), float(tw[-1])),
        "K": K,
        "K_eff_Cm": keCm,
        "K_eff_Cv": keCv,
    }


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
        method = str(getattr(spec, "method", "ls") or "ls").strip().lower()
        if method not in ("ls", "projection"):
            raise ValueError(f"OscillatorSpec.method must be 'ls' or 'projection', got {method!r}")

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

        if method == "projection":
            proj = _evaluate_projection(
                y,
                F,
                dt,
                md,
                rho_DU,
                t_range=getattr(spec, "t_range", None),
                n_blocks=int(getattr(spec, "n_blocks", DEFAULT_N_BLOCKS) or DEFAULT_N_BLOCKS),
            )
            row.update(proj)
            rows.append(row)
            continue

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
    "estimate_f0_welch",
    "evaluate_oscillator",
    "stokes_wang_coefficients",
    "attach_oscillator_residuals",
]
