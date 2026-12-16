"""
Calibrated patch implied-identifiability (Moju 2.8.0 #74).

Applies to constitutive audits (pointwise governing parameter or closure term vs
declared). Laminar laws: governing coefficient, not eddy viscosity.
Turbulence-closure rows: closure viscous term vs field-implied. API names unchanged.

**Experimental (2.9.0 record correction).** A every-cell re-score of saved
``_item1_28_cells.json`` under amendment E fails criterion 1D (abstained cells
scored as zero calibrated retention). The API is retained; default remains
``implied_identifiability="legacy"``. See ``docs/design/2.8.0-item1-rescore.md``.

Opt-in pipeline: uniform patches → patch LS/quotient → EIV attenuation gate
(η_att=0.10) → optional deattenuation → noise-aware half-width Y_EIV →
conformal scale s → patch verdicts. Default ``implied_identifiability="legacy"``
leaves prior behaviour unchanged.

Conformal ``s``: default ``s = 1`` with ``conformal_status="s_default_uncalibrated"``.
Callers may set ``constants["implied_conformal_scale"]`` from an exchangeable
calibration split. No shipped cross-family default s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from moju.monitor.implied_verdicts import (
    VERDICT_CONSISTENT,
    VERDICT_DEPARTS,
    VERDICT_NOT_IDENTIFIABLE,
    VERDICT_UNRELIABLE,
    VERDICT_NAMES,
    resolve_declared_parameter,
)

PATCH_SIZE_1D = 8
PATCH_SIZE_2D = 8
MIN_CALIBRATION_PATCHES = 20
DEFAULT_NOISE_ESTIMATE = "spectral_tail"
ETA_ATT = 0.10
TAU = 1e-12


@dataclass
class CalibratedPatchResult:
    patch_value: np.ndarray
    error_half_width: np.ndarray
    conformal_scale: float
    identifiable_mask: np.ndarray
    verdict_per_patch: np.ndarray
    verdict_summary: Dict[str, Any]
    noise_provenance: Dict[str, Any]
    patch_index_map: np.ndarray  # same shape as field spatial, -1 = no patch
    n_patches: int
    n_retained: int
    status: str  # ok | skipped_conformal | insufficient | skipped_insufficient_calibration
    eiv_lambda: np.ndarray = field(default_factory=lambda: np.array([]))
    eiv_bias_frac: np.ndarray = field(default_factory=lambda: np.array([]))
    conformal_status: str = "s_default_uncalibrated"


def uniform_patches(
    shape: Tuple[int, ...],
    *,
    size_1d: int = PATCH_SIZE_1D,
    size_2d: int = PATCH_SIZE_2D,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Partition ``shape`` into non-overlapping patches.

    Incomplete edge patches are omitted (caller marks those points unreliable).
    Returns (list of boolean masks matching ``shape``, index_map with patch id or -1).
    """
    shape = tuple(int(s) for s in shape)
    index_map = -np.ones(shape, dtype=int)
    masks: List[np.ndarray] = []
    if len(shape) == 1:
        n = shape[0]
        pid = 0
        for i0 in range(0, n - size_1d + 1, size_1d):
            m = np.zeros(shape, dtype=bool)
            m[i0 : i0 + size_1d] = True
            masks.append(m)
            index_map[i0 : i0 + size_1d] = pid
            pid += 1
        return masks, index_map
    # Use last two axes as spatial for (nt, nx) or (ny, nx); patches on last axis (1D space)
    # or last two for pure 2D.
    if len(shape) == 2:
        # Treat as 2D spatial if both dims large; else (nt, nx) → patch along nx per row group
        n0, n1 = shape
        if n0 <= 4 * size_2d and n1 >= size_1d:
            # time × space: patch along space, full time or per-time? Plan: 1D patches of 8
            # contiguous spatial points — apply per time slice independently would explode.
            # Use spatial-only patches: mask is True for all t at those x indices.
            pid = 0
            for j0 in range(0, n1 - size_1d + 1, size_1d):
                m = np.zeros(shape, dtype=bool)
                m[:, j0 : j0 + size_1d] = True
                masks.append(m)
                index_map[:, j0 : j0 + size_1d] = pid
                pid += 1
            return masks, index_map
        # 2D blocks
        pid = 0
        for i0 in range(0, n0 - size_2d + 1, size_2d):
            for j0 in range(0, n1 - size_2d + 1, size_2d):
                m = np.zeros(shape, dtype=bool)
                m[i0 : i0 + size_2d, j0 : j0 + size_2d] = True
                masks.append(m)
                index_map[i0 : i0 + size_2d, j0 : j0 + size_2d] = pid
                pid += 1
        return masks, index_map
    # (nt, ny, nx) or higher: patch on last axis
    n_last = shape[-1]
    pid = 0
    for j0 in range(0, n_last - size_1d + 1, size_1d):
        m = np.zeros(shape, dtype=bool)
        m[..., j0 : j0 + size_1d] = True
        masks.append(m)
        index_map[..., j0 : j0 + size_1d] = pid
        pid += 1
    return masks, index_map


def _masked_last_axis_rows(field: np.ndarray, mask: np.ndarray) -> List[np.ndarray]:
    """Collect last-axis rows inside the patch (avoids flatten row-jump artifacts)."""
    arr = np.asarray(field, dtype=float)
    m = np.asarray(mask, dtype=bool)
    if arr.shape != m.shape:
        return [arr[m].reshape(-1)]
    if arr.ndim == 1:
        return [arr[m]]
    lead = int(np.prod(arr.shape[:-1]))
    flat_a = arr.reshape(lead, arr.shape[-1])
    flat_m = m.reshape(lead, m.shape[-1])
    rows: List[np.ndarray] = []
    for i in range(lead):
        if flat_m[i].any():
            rows.append(flat_a[i, flat_m[i]])
    return rows


def _spectral_tail_noise(field: np.ndarray, mask: np.ndarray) -> float:
    """RMS of upper half of |FFT| along the last axis (high-wavenumber tail)."""
    tails: List[float] = []
    for sig in _masked_last_axis_rows(field, mask):
        if sig.size < 8:
            continue
        spec = np.fft.rfft(sig - sig.mean())
        if spec.size < 4:
            tails.append(float(np.std(sig)) * 0.1)
            continue
        half = spec.size // 2
        tail = spec[half:]
        tails.append(
            float(np.sqrt(np.mean(np.abs(tail) ** 2)) / max(math.sqrt(sig.size), 1.0))
        )
    return float(np.median(tails)) if tails else 0.0


def _level_residual_noise(field: np.ndarray, mask: np.ndarray) -> float:
    """Fallback: RMS of consecutive differences as a noise proxy."""
    parts: List[float] = []
    for vals in _masked_last_axis_rows(field, mask):
        if vals.size < 3:
            continue
        d = np.diff(vals)
        parts.append(float(np.sqrt(np.mean(d**2))) * 0.5)
    return float(np.median(parts)) if parts else 0.0


def patch_quotient_estimate(
    num: np.ndarray,
    den: np.ndarray,
    mask: np.ndarray,
) -> Tuple[float, float, bool]:
    """
    Patch LS / quotient: ν̃ = (num·den)/(den·den); return (value, rms_residual, ok).
    """
    n = np.asarray(num, dtype=float)[mask].reshape(-1)
    d = np.asarray(den, dtype=float)[mask].reshape(-1)
    ok = np.isfinite(n) & np.isfinite(d) & (np.abs(d) > 1e-14)
    if int(ok.sum()) < 2:
        return float("nan"), float("nan"), False
    n = n[ok]
    d = d[ok]
    denom = float(np.dot(d, d))
    if denom <= 0.0:
        return float("nan"), float("nan"), False
    val = float(np.dot(n, d) / denom)
    resid = n - val * d
    rms = float(np.sqrt(np.mean(resid**2)))
    return val, rms, True


def _second_diff_noise(field: np.ndarray, mask: np.ndarray) -> float:
    """White-noise RMS via second differences (Var(Δ²)≈6σ²); small on smooth analytics."""
    parts: List[float] = []
    for vals in _masked_last_axis_rows(field, mask):
        if vals.size < 4:
            continue
        d2 = np.diff(vals, n=2)
        parts.append(float(np.std(d2) / math.sqrt(6.0)))
    return float(np.median(parts)) if parts else 0.0


def estimate_noise_term(
    field: np.ndarray,
    mask: np.ndarray,
    method: str = DEFAULT_NOISE_ESTIMATE,
) -> Tuple[float, str]:
    method = str(method or DEFAULT_NOISE_ESTIMATE).strip().lower()
    if method == "level_residual":
        return _level_residual_noise(field, mask), "level_residual"
    if method == "second_diff":
        return _second_diff_noise(field, mask), "second_diff"
    # default spectral; fall back if too short
    if np.asarray(field)[mask].size < 16:
        return _level_residual_noise(field, mask), "level_residual_fallback"
    # Prefer second-diff when spectral overflags smooth analytic regressors
    spec = _spectral_tail_noise(field, mask)
    sd = _second_diff_noise(field, mask)
    if sd > 0.0 and spec > 4.0 * sd:
        return sd, "second_diff_floor"
    return min(spec, sd) if sd > 0.0 else spec, "spectral_tail"


def conformal_scale(
    values: Sequence[float],
    half_widths: Sequence[float],
    truth: float,
    *,
    nominal: float = 0.90,
    min_patches: int = MIN_CALIBRATION_PATCHES,
) -> Tuple[float, str]:
    """
    Smallest s ≥ 1 such that empirical coverage of truth ∈ [v ± s Y] ≥ nominal.
    """
    vals = np.asarray(values, dtype=float)
    ys = np.asarray(half_widths, dtype=float)
    ok = np.isfinite(vals) & np.isfinite(ys) & (ys > 0)
    n = int(ok.sum())
    if n < int(min_patches):
        return 1.0, "skipped"
    v = vals[ok]
    y = ys[ok]
    # scores: |v - truth| / Y
    scores = np.abs(v - float(truth)) / np.maximum(y, TAU)
    # conformal quantile
    level = math.ceil((n + 1) * float(nominal)) / n
    level = min(max(level, 0.0), 1.0)
    q = float(np.quantile(scores, level, method="higher"))
    s = max(1.0, q)
    return s, "ok"


def coverage_pass_threshold(nominal: float, n_retained: int) -> float:
    """p - 2 sqrt(p(1-p)/n)."""
    p = float(nominal)
    n = max(int(n_retained), 1)
    return p - 2.0 * math.sqrt(p * (1.0 - p) / n)


def run_calibrated_patches(
    *,
    numerator: Any,
    denominator: Any,
    field_for_noise: Any,
    declared: float,
    conformal_s: float = 1.0,
    noise_method: str = DEFAULT_NOISE_ESTIMATE,
    base_half_width: Optional[float] = None,
    patch_size_1d: int = PATCH_SIZE_1D,
    patch_size_2d: int = PATCH_SIZE_2D,
    eiv_gate: bool = True,
    eiv_deattenuate: bool = True,
    eta_att: float = ETA_ATT,
    conformal_status: str = "s_default_uncalibrated",
) -> CalibratedPatchResult:
    """
    Core calibrated-patch pipeline on matching ``numerator``/``denominator`` fields.

    EIV gate (frozen η_att=0.10): estimate regressor noise on ``denominator``,
    form λ̂ = max(d̄²−σ̂²,0)/d̄², retain only if bias_frac=1−λ̂ ≤ η_att.
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    noise_field = np.asarray(field_for_noise, dtype=float)
    if num.shape != den.shape:
        raise ValueError("numerator and denominator shapes must match")
    masks, index_map = uniform_patches(
        num.shape, size_1d=patch_size_1d, size_2d=patch_size_2d
    )
    n_patches = len(masks)
    values = np.full(n_patches, np.nan)
    half = np.full(n_patches, np.nan)
    identifiable = np.zeros(n_patches, dtype=bool)
    verdicts = np.full(n_patches, VERDICT_NOT_IDENTIFIABLE, dtype=int)
    eiv_lam = np.full(n_patches, np.nan)
    eiv_bias = np.full(n_patches, np.nan)
    noise_methods_used: List[str] = []

    for i, m in enumerate(masks):
        val, rms, ok = patch_quotient_estimate(num, den, m)
        if not ok or not math.isfinite(val):
            verdicts[i] = VERDICT_UNRELIABLE
            continue
        den_m = np.asarray(den, dtype=float)[m]
        d2_mean = float(np.mean(den_m**2))
        den_rms = float(np.sqrt(d2_mean)) + TAU
        # Regressor noise on d; also floor by primary-field noise (FD-amplified proxy)
        sig_d, nprov_d = estimate_noise_term(den, m, noise_method)
        sig_u, nprov_u = estimate_noise_term(noise_field, m, noise_method)
        noise_methods_used.extend([nprov_d, nprov_u])
        # Second-derivative / regressor noise is at least the field noise scale
        sig_eta = max(float(sig_d), float(sig_u))
        sig2 = float(sig_eta) ** 2
        lam = max(d2_mean - sig2, 0.0) / max(d2_mean, TAU)
        bias_frac = 1.0 - lam
        eiv_lam[i] = lam
        eiv_bias[i] = bias_frac
        if eiv_gate and bias_frac > float(eta_att):
            verdicts[i] = VERDICT_NOT_IDENTIFIABLE
            continue
        # Residual check: drop patches whose LS residual is a large fraction of the model signal
        if rms > 0.15 * max(abs(val), TAU) * den_rms:
            verdicts[i] = VERDICT_UNRELIABLE
            continue

        if eiv_deattenuate and lam >= (1.0 - float(eta_att)) and lam >= 0.5:
            val = val / max(lam, TAU)

        n_term = sig_u
        y_base = float(base_half_width) if base_half_width is not None else (rms / den_rms)
        # Y_EIV² = Y_2.7² + ν̂² · σ̂_η² / max(d̄² − σ̂_η², τ²)
        y27 = math.sqrt(max(y_base, 0.0) ** 2 + (n_term / den_rms) ** 2)
        y_eiv_extra = (val**2) * sig2 / max(d2_mean - sig2, TAU**2)
        y = math.sqrt(max(y27, 0.0) ** 2 + max(y_eiv_extra, 0.0))
        y = max(y, TAU)
        values[i] = val
        half[i] = float(conformal_s) * y
        identifiable[i] = True
        lo = val - half[i]
        hi = val + half[i]
        if lo <= float(declared) <= hi:
            verdicts[i] = VERDICT_CONSISTENT
        else:
            verdicts[i] = VERDICT_DEPARTS

    n_ret = int(identifiable.sum())
    summary = {
        "n_patches": n_patches,
        "n_retained": n_ret,
        "n_consistent": int(np.sum(verdicts == VERDICT_CONSISTENT)),
        "n_departs": int(np.sum(verdicts == VERDICT_DEPARTS)),
        "n_unreliable": int(np.sum(verdicts == VERDICT_UNRELIABLE)),
        "n_not_identifiable": int(np.sum(verdicts == VERDICT_NOT_IDENTIFIABLE)),
        "conformal_scale": float(conformal_s),
        "conformal_status": str(conformal_status),
        "eta_att": float(eta_att),
        "verdict_names": {int(k): v for k, v in VERDICT_NAMES.items()},
    }
    return CalibratedPatchResult(
        patch_value=values,
        error_half_width=half,
        conformal_scale=float(conformal_s),
        identifiable_mask=identifiable,
        verdict_per_patch=verdicts,
        verdict_summary=summary,
        noise_provenance={
            "method": noise_method,
            "methods_used": sorted(set(noise_methods_used)),
        },
        patch_index_map=index_map,
        n_patches=n_patches,
        n_retained=n_ret,
        status="ok",
        eiv_lambda=eiv_lam,
        eiv_bias_frac=eiv_bias,
        conformal_status=str(conformal_status),
    )


def broadcast_patch_values(
    result: CalibratedPatchResult,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pointwise (value, retained_mask) with patch values broadcast to member points."""
    shape = result.patch_index_map.shape
    vals = np.full(shape, np.nan, dtype=float)
    retained = np.zeros(shape, dtype=bool)
    for pid in range(result.n_patches):
        if not result.identifiable_mask[pid]:
            continue
        sel = result.patch_index_map == pid
        vals[sel] = result.patch_value[pid]
        retained[sel] = True
    return vals, retained


def legacy_point_identifiable(
    term_fraction: Any,
    *,
    threshold: float = 0.1,
) -> np.ndarray:
    tf = np.asarray(term_fraction, dtype=float)
    return np.isfinite(tf) & (tf >= float(threshold))


def enrich_debug_with_calibrated_patch(
    debug: Mapping[str, Any],
    *,
    numerator: Any,
    denominator: Any,
    field_for_noise: Any,
    constants: Mapping[str, Any],
    law_name: Optional[str] = None,
    conformal_s: float = 1.0,
    noise_method: str = DEFAULT_NOISE_ESTIMATE,
    eiv_gate: bool = True,
    eiv_deattenuate: bool = True,
    conformal_status: str = "s_default_uncalibrated",
) -> Dict[str, Any]:
    """Attach calibrated-patch meta onto an implied closure debug dict."""
    out = dict(debug)
    declared = resolve_declared_parameter(constants, law_name=law_name)
    if declared is None:
        out["calibrated_patch"] = {"status": "no_declared_parameter"}
        return out
    user_s = constants.get("implied_conformal_scale")
    if user_s is not None:
        conformal_s = float(user_s)
        conformal_status = "user"
        conformal_source = "user"
    else:
        conformal_source = "default"
    result = run_calibrated_patches(
        numerator=numerator,
        denominator=denominator,
        field_for_noise=field_for_noise,
        declared=float(declared),
        conformal_s=float(conformal_s),
        noise_method=noise_method,
        eiv_gate=eiv_gate,
        eiv_deattenuate=eiv_deattenuate,
        conformal_status=conformal_status,
    )
    out["calibrated_patch"] = {
        "patch_value": result.patch_value,
        "error_half_width": result.error_half_width,
        "conformal_scale": result.conformal_scale,
        "conformal_status": result.conformal_status,
        "conformal_source": conformal_source,
        "identifiable_mask": result.identifiable_mask,
        "verdict_per_patch": result.verdict_per_patch,
        "verdict_summary": result.verdict_summary,
        "noise_provenance": result.noise_provenance,
        "patch_index_map": result.patch_index_map,
        "eiv_lambda": result.eiv_lambda,
        "eiv_bias_frac": result.eiv_bias_frac,
        "status": result.status,
        "failure_type": None,
    }
    out["identifiable"] = bool(result.n_retained > 0)
    out["status"] = "ok" if result.n_retained > 0 else "not_identifiable"
    out["n_identifiable"] = int(result.n_retained)
    out["n_total"] = int(result.n_patches)
    return out


__all__ = [
    "PATCH_SIZE_1D",
    "PATCH_SIZE_2D",
    "MIN_CALIBRATION_PATCHES",
    "ETA_ATT",
    "CalibratedPatchResult",
    "uniform_patches",
    "patch_quotient_estimate",
    "estimate_noise_term",
    "conformal_scale",
    "coverage_pass_threshold",
    "run_calibrated_patches",
    "broadcast_patch_values",
    "legacy_point_identifiable",
    "enrich_debug_with_calibrated_patch",
]
