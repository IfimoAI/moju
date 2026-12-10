"""
Opt-in integral conservation budgets (Moju 2.8.0 / issue #76, retry v3).

Supports **1D and 2D rectangular** control volumes. Category ``conservation``
appears only when specs are provided.

Dual checks (OR flag): RMS of ``B(t)`` and signed time-mean of ``B(t)``.
Flag each check when ``T >= 3*E_sys + κ_s*E_noise`` (Šidák κ_s on the noise
term only; systematic floors keep multiplier 3). Scored residual is a
κ-normalized max ratio (scale_k = 1) so auditor High-cut stays at κ = 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import jax.numpy as jnp
import numpy as np

ArrayLike = Any

FAILURE_MASS = "conservation_mass"
FAILURE_MOMENTUM = "conservation_momentum"
FAILURE_ENERGY = "conservation_energy"

KAPPA = 3.0
# Šidák-scaled noise multiplier: 3 * z_{1-α1} / z_{0.99}, α1 = 1-sqrt(0.99)
KAPPA_SIDAK = 3.321
EPS_QUAD = 1.0e-6
C_TRUNC = 1.0 / 6.0
TRUNC_ORDER = 2
HIGHPASS_LEN = 5
DEFAULT_NOISE_ESTIMATE = "spectral_tail"

_FAILURE_BY_QUANTITY = {
    "mass": FAILURE_MASS,
    "momentum": FAILURE_MOMENTUM,
    "energy": FAILURE_ENERGY,
}


@dataclass
class ConservationSpec:
    """Opt-in conservation budget over a global or rectangular control volume."""

    quantity: str  # mass|momentum|energy
    volume: Union[str, Mapping[str, Any]] = "global"
    law_hints: Optional[Sequence[str]] = None
    name: Optional[str] = None


def _as_array(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=float)


def _volume_id(volume: Union[str, Mapping[str, Any]]) -> str:
    if isinstance(volume, str):
        return volume
    return str(volume.get("name") or volume.get("id") or "control")


def _trapz_weights(n: int) -> np.ndarray:
    w = np.ones(max(n, 0), dtype=float)
    if n >= 2:
        w[0] = 0.5
        w[-1] = 0.5
    return w


def _volume_slices(
    shape: Tuple[int, ...],
    volume: Union[str, Mapping[str, Any]],
) -> Tuple[slice, ...]:
    """Return slices selecting the control volume on spatial axes (all time kept)."""
    ndim_space = max(len(shape) - 1, 0)  # leading axis = time
    if isinstance(volume, str) or (
        isinstance(volume, Mapping)
        and str(volume.get("name", "global")).lower() == "global"
        and "mask" not in volume
        and "bounds" not in volume
        and "bounds_x" not in volume
        and "bounds_y" not in volume
    ):
        return (slice(None),) + tuple(slice(None) for _ in range(ndim_space))

    assert isinstance(volume, Mapping)
    if "mask" in volume:
        # Full shape mask handled separately; return full slices.
        return (slice(None),) + tuple(slice(None) for _ in range(ndim_space))

    # 1D bounds on last axis
    if "bounds" in volume and "bounds_x" not in volume:
        i0, i1 = volume["bounds"]
        return (slice(None),) + tuple(
            slice(None) if ax < ndim_space - 1 else slice(int(i0), int(i1))
            for ax in range(ndim_space)
        )

    # 2D box: bounds_x on last axis, bounds_y on second-to-last
    if "bounds_x" in volume or "bounds_y" in volume:
        if ndim_space < 2:
            raise ValueError("2D volume bounds require a field with (t, y, x) axes")
        bx = volume.get("bounds_x", (0, shape[-1]))
        by = volume.get("bounds_y", (0, shape[-2]))
        ix0, ix1 = int(bx[0]), int(bx[1])
        iy0, iy1 = int(by[0]), int(by[1])
        return (slice(None), slice(iy0, iy1), slice(ix0, ix1))

    return (slice(None),) + tuple(slice(None) for _ in range(ndim_space))


def _volume_mask(shape: Tuple[int, ...], volume: Union[str, Mapping[str, Any]]) -> np.ndarray:
    if isinstance(volume, Mapping) and "mask" in volume:
        return np.asarray(volume["mask"], dtype=bool)
    sl = _volume_slices(shape, volume)
    m = np.zeros(shape, dtype=bool)
    m[sl] = True
    return m


def _dt_central(series: np.ndarray, ht: float) -> np.ndarray:
    s = np.asarray(series, dtype=float)
    out = np.zeros_like(s)
    if s.shape[0] < 2:
        return out
    out[1:-1] = (s[2:] - s[:-2]) / (2.0 * ht)
    out[0] = (s[1] - s[0]) / ht
    out[-1] = (s[-1] - s[-2]) / ht
    return out


def _dt_stencil_sum_sq() -> float:
    """sum c_k^2 for interior central ∂t (c = ±1/2); used in Var(∂t I)."""
    return 0.5


def _higher_diff(series: np.ndarray, order: int) -> np.ndarray:
    """Forward finite difference of given order along axis 0."""
    s = np.asarray(series, dtype=float)
    out = s
    for _ in range(int(order)):
        if out.shape[0] < 2:
            return np.zeros_like(s)
        out = np.diff(out, axis=0)
    return out


def _spectral_tail_noise(field: np.ndarray, mask: np.ndarray) -> float:
    import math

    vals = np.asarray(field, dtype=float)[mask]
    if vals.size < 8:
        return 0.0
    sig = vals.reshape(-1)
    spec = np.fft.rfft(sig - sig.mean())
    if spec.size < 4:
        return float(np.std(sig)) * 0.1
    half = spec.size // 2
    tail = spec[half:]
    return float(np.sqrt(np.mean(np.abs(tail) ** 2)) / max(math.sqrt(sig.size), 1.0))


def _level_residual_noise(field: np.ndarray, mask: np.ndarray) -> float:
    vals = np.asarray(field, dtype=float)[mask].reshape(-1)
    if vals.size < 3:
        return 0.0
    d = np.diff(vals)
    return float(np.sqrt(np.mean(d**2))) * 0.5


def estimate_noise_term(
    field: np.ndarray,
    mask: np.ndarray,
    method: str = DEFAULT_NOISE_ESTIMATE,
) -> Tuple[float, str]:
    method = str(method or DEFAULT_NOISE_ESTIMATE).strip().lower()
    if method == "level_residual":
        return _level_residual_noise(field, mask), "level_residual"
    if np.asarray(field)[mask].size < 16:
        return _level_residual_noise(field, mask), "level_residual_fallback"
    return _spectral_tail_noise(field, mask), "spectral_tail"


def _highpass_along_axis(arr: np.ndarray, axis: int, length: int = HIGHPASS_LEN) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    n = a.shape[axis]
    if n < 3 or length < 2:
        d = np.diff(a, axis=axis)
        # pad to original length
        pad_shape = list(a.shape)
        pad_shape[axis] = 1
        pad = np.zeros(pad_shape, dtype=float)
        return np.concatenate([d, pad], axis=axis)
    k = min(int(length), n if n % 2 == 1 else n - 1)
    if k < 3:
        k = 3 if n >= 3 else n
    if k % 2 == 0:
        k -= 1
    kernel = np.ones(k, dtype=float) / float(k)
    # move axis to last for convolve
    b = np.moveaxis(a, axis, -1)
    flat = b.reshape(-1, b.shape[-1])
    out = np.empty_like(flat)
    for i in range(flat.shape[0]):
        sm = np.convolve(flat[i], kernel, mode="same")
        out[i] = flat[i] - sm
    return np.moveaxis(out.reshape(b.shape), -1, axis)


def _series_noise_sigma(series: np.ndarray, method: str = DEFAULT_NOISE_ESTIMATE) -> Tuple[float, str]:
    """
    Noise scale of a 1D time series (e.g. I(t) or a face flux).

    Estimating σ on the *already integrated* series is the operational form of
    correlation-aware propagation: spatial correlation is folded into Var(I) by
    the trapezoid sum before the noise estimator runs.
    """
    s = np.asarray(series, dtype=float).reshape(-1)
    if s.size < 2:
        return 0.0, "empty"
    return estimate_noise_term(s[:, None], np.ones((s.size, 1), dtype=bool), method)


def _normalized_autocorr_1d(samples_2d: np.ndarray, max_lag: int) -> np.ndarray:
    """samples_2d: (n_realizations, n_points). Returns rho[0..max_lag] with rho[0]=1."""
    max_lag = int(max(0, max_lag))
    rho = np.zeros(max_lag + 1, dtype=float)
    rho[0] = 1.0
    if samples_2d.size == 0 or samples_2d.shape[1] < 2:
        return rho
    x = samples_2d - samples_2d.mean(axis=1, keepdims=True)
    g0 = float(np.mean(x * x))
    if not np.isfinite(g0) or g0 <= 1e-30:
        return rho
    for lag in range(1, max_lag + 1):
        if lag >= x.shape[1]:
            break
        g = float(np.mean(x[:, :-lag] * x[:, lag:]))
        rho[lag] = g / g0
    return rho


def _exponential_acf_from_field(field: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """
    High-pass residual → lag-1 correlation → exponential ACF ρ(ℓ)=φ^ℓ (always PSD).

    Used as a diagnostic / cross-check quadratic form; primary E_noise uses
    :func:`_series_noise_sigma` on I(t).
    """
    f = np.asarray(field, dtype=float)
    m = np.asarray(mask, dtype=bool)
    residual = _highpass_along_axis(f, axis=axis)
    n = f.shape[axis]
    res_m = np.moveaxis(residual, axis, -1)
    mask_m = np.moveaxis(m, axis, -1)
    strips = []
    flat_res = res_m.reshape(-1, n)
    flat_m = mask_m.reshape(-1, n)
    for i in range(flat_res.shape[0]):
        idx = np.where(flat_m[i])[0]
        if idx.size < 3:
            continue
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        if i1 - i0 < 3:
            continue
        strips.append(flat_res[i, i0:i1])
    if not strips:
        return np.array([1.0])
    L = min(s.size for s in strips)
    mat = np.stack([s[:L] for s in strips], axis=0)
    emp = _normalized_autocorr_1d(mat, max_lag=1)
    phi = float(np.clip(emp[1] if emp.size > 1 else 0.0, 0.0, 0.999))
    lags = np.arange(L)
    return phi ** lags


def _var_trapz_quadratic(
    sigma: float,
    h: float,
    weights: np.ndarray,
    rho_hat: np.ndarray,
) -> float:
    """Var(h * sum w_i ε_i) with Corr(ε_i,ε_j)=rho(|i-j|); rho must yield PSD (e.g. exp ACF)."""
    w = np.asarray(weights, dtype=float)
    n = w.size
    if n == 0 or sigma <= 0.0:
        return 0.0
    r = np.asarray(rho_hat, dtype=float)
    C = np.empty((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            lag = abs(i - j)
            C[i, j] = r[lag] if lag < r.size else 0.0
    quad = float(np.dot(w, C @ w))
    # Floor at independent-point variance so a bad ACF cannot under-shoot white.
    quad = max(quad, float(np.sum(w * w)))
    return float(max(sigma, 0.0) ** 2 * float(h) ** 2 * quad)


def _var_trapz_2d_separable(
    sigma: float,
    hx: float,
    hy: float,
    wx: np.ndarray,
    wy: np.ndarray,
    rho_x: np.ndarray,
    rho_y: np.ndarray,
) -> float:
    vx = _var_trapz_quadratic(1.0, hx, wx, rho_x)
    vy = _var_trapz_quadratic(1.0, hy, wy, rho_y)
    return float(max(sigma, 0.0) ** 2 * vx * vy)


def _integrate_spatial(
    field: np.ndarray,
    hx: float,
    hy: Optional[float],
    mask: np.ndarray,
) -> np.ndarray:
    """Trapezoid integral over spatial axes; returns (nt,)."""
    f = np.asarray(field, dtype=float)
    m = np.asarray(mask, dtype=bool)
    masked = np.where(m, f, 0.0)
    if f.ndim == 1:
        # (nx,) → promote
        masked = masked[None, ...]
        m = m[None, ...]
    if masked.ndim == 2:
        # (nt, nx)
        n = masked.shape[-1]
        w = _trapz_weights(n)
        w_b = np.broadcast_to(w, masked.shape)
        w_eff = np.where(m, w_b, 0.0)
        return np.sum(masked * w_eff, axis=-1) * float(hx)
    # (nt, ny, nx)
    ny, nx = masked.shape[-2], masked.shape[-1]
    wx = _trapz_weights(nx)
    wy = _trapz_weights(ny)
    hy_v = float(hy if hy is not None else 1.0)
    # product weights
    W = wy[:, None] * wx[None, :]
    W_b = np.broadcast_to(W, masked.shape)
    w_eff = np.where(m, W_b, 0.0)
    return np.sum(masked * w_eff, axis=(-2, -1)) * float(hx) * hy_v


def _face_flux_1d(flux: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Outflow − inflow on last axis for each time."""
    f = np.asarray(flux, dtype=float)
    # find left/right indices with mask support
    m = np.asarray(mask, dtype=bool)
    # use global faces of the masked bbox
    if f.ndim == 1:
        f = f[None, ...]
        m = m[None, ...]
    # along last axis
    any_t = np.any(m.reshape(m.shape[0], -1), axis=1)
    # indices
    nx = f.shape[-1]
    # left = first True along x for each (t,...)
    left_idx = np.argmax(m, axis=-1)
    # right = last True
    rev = m[..., ::-1]
    right_from_end = np.argmax(rev, axis=-1)
    right_idx = nx - 1 - right_from_end
    # gather
    t_idx = np.arange(f.shape[0])
    # If higher spatial dims, take mean over them for face value... for 1D ok
    if f.ndim == 2:
        left = f[t_idx, left_idx]
        right = f[t_idx, right_idx]
        return right - left
    # (nt, ny, nx): integrate face along y with trapz — handled in 2D path
    raise NotImplementedError("use _closed_flux_2d for 2D")


def _closed_flux_2d(
    fx: np.ndarray,
    fy: np.ndarray,
    hx: float,
    hy: float,
    sl: Tuple[slice, ...],
) -> np.ndarray:
    """
    ∮ F·n ds on rectangular box from slices (t, y, x).
    Outward: +Fx at x-max, −Fx at x-min, +Fy at y-max, −Fy at y-min.
    """
    fx_v = np.asarray(fx, dtype=float)[sl]
    fy_v = np.asarray(fy, dtype=float)[sl]
    # shapes (nt, ny_box, nx_box)
    wy = _trapz_weights(fx_v.shape[-2])
    wx = _trapz_weights(fx_v.shape[-1])
    # x-faces: integrate in y
    fx_left = fx_v[..., 0]
    fx_right = fx_v[..., -1]
    face_x = (np.sum(fx_right * wy, axis=-1) - np.sum(fx_left * wy, axis=-1)) * float(hy)
    # y-faces: integrate in x
    fy_lo = fy_v[..., 0, :]
    fy_hi = fy_v[..., -1, :]
    face_y = (np.sum(fy_hi * wx, axis=-1) - np.sum(fy_lo * wx, axis=-1)) * float(hx)
    return face_x + face_y


def _resolve_fields(
    state: Mapping[str, Any],
    quantity: str,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Return (dens, flux_x, flux_y, source).

    1D: flux_y is None; flux_x is the 1D face flux.
    2D: both flux components when present.
    """
    q = quantity.lower()
    if q == "mass":
        dens = state.get("rho", state.get("mass", state.get("u")))
        fx = state.get("rho_u", state.get("mass_flux", state.get("mass_flux_x", state.get("u_flux"))))
        fy = state.get("rho_v", state.get("mass_flux_y", state.get("v_flux")))
        src = state.get("mass_source", state.get("S_mass"))
    elif q == "momentum":
        dens = state.get("momentum", state.get("rho_u", state.get("u")))
        fx = state.get("momentum_flux", state.get("momentum_flux_x", state.get("u_flux")))
        fy = state.get("momentum_flux_y")
        src = state.get("momentum_source", state.get("S_momentum"))
    elif q == "energy":
        dens = state.get("energy", state.get("e", state.get("E")))
        fx = state.get("energy_flux", state.get("energy_flux_x", state.get("e_flux")))
        fy = state.get("energy_flux_y")
        src = state.get("energy_source", state.get("S_energy"))
    else:
        raise ValueError(f"unsupported ConservationSpec.quantity {quantity!r}")
    if dens is None:
        raise KeyError(f"conservation {q}: density/field missing from state")
    dens_a = _as_array(dens)
    if dens_a.ndim >= 2 and dens_a.shape[-1] == 1:
        dens_a = dens_a[..., 0]
    fx_a = None if fx is None else _as_array(fx)
    fy_a = None if fy is None else _as_array(fy)
    src_a = None if src is None else _as_array(src)
    for arr_name, arr in (("fx", fx_a), ("fy", fy_a), ("src", src_a)):
        if arr is not None and arr.ndim >= 2 and arr.shape[-1] == 1:
            if arr_name == "fx":
                fx_a = arr[..., 0]
            elif arr_name == "fy":
                fy_a = arr[..., 0]
            else:
                src_a = arr[..., 0]
    return dens_a, fx_a, fy_a, src_a


def _spacing(state: Mapping[str, Any], constants: Mapping[str, Any]) -> Tuple[float, float, float]:
    hx = float(constants.get("hx", 0.0) or 0.0)
    hy = float(constants.get("hy", 0.0) or 0.0)
    ht = float(constants.get("ht", 0.0) or 0.0)
    if hx <= 0.0 and "x" in state:
        x = np.asarray(state["x"]).reshape(-1)
        if x.size >= 2:
            hx = float(abs(x[1] - x[0]))
    if hy <= 0.0 and "y" in state:
        y = np.asarray(state["y"]).reshape(-1)
        if y.size >= 2:
            hy = float(abs(y[1] - y[0]))
    if ht <= 0.0 and "t" in state:
        t = np.asarray(state["t"]).reshape(-1)
        if t.size >= 2:
            ht = float(abs(t[1] - t[0]))
    if hx <= 0.0:
        hx = 1.0
    if ht <= 0.0:
        ht = 1.0
    # hy may stay 0 for pure 1D
    return hx, hy, ht


def _roundoff_dt(I: np.ndarray, ht: float) -> float:
    from moju.monitor.implied_error_estimates import roundoff_derivative_error_scalar

    if I.size == 0:
        return 0.0
    return float(roundoff_derivative_error_scalar(I, ht, deriv_order=1, fd_order=2))


def _promote_time(dens: np.ndarray, *others: Optional[np.ndarray]) -> Tuple:
    if dens.ndim == 1:
        dens = dens[None, ...]
        out_others = []
        for o in others:
            if o is not None and o.ndim == 1:
                out_others.append(o[None, ...])
            else:
                out_others.append(o)
        return (dens, *out_others)
    return (dens, *others)


def _normalized_acf_1d(series: np.ndarray) -> np.ndarray:
    """Normalized autocovariance ρ̂(ℓ) of a 1D series (mean-removed); ρ̂(0)=1."""
    s = np.asarray(series, dtype=float).reshape(-1)
    n = int(s.size)
    rho = np.zeros(max(n, 1), dtype=float)
    rho[0] = 1.0
    if n < 2:
        return rho
    x = s - float(np.mean(s))
    g0 = float(np.dot(x, x))
    if not np.isfinite(g0) or g0 <= 1e-30:
        return rho
    for lag in range(1, n):
        g = float(np.dot(x[:-lag], x[lag:]))
        rho[lag] = g / g0
    return rho


def _n_eff_from_series(series: np.ndarray) -> float:
    """
    Effective sample size from ACF of B(t).

    n_eff = n_t / (1 + 2 Σ_ℓ (1 − ℓ/n_t) ρ̂_B(ℓ)), clipped to [1, n_t].
    Falls back to exponential ACF from lag-1 if the empirical ACF is
    ill-conditioned (negative/NaN variance inflation).
    """
    s = np.asarray(series, dtype=float).reshape(-1)
    n_t = int(s.size)
    if n_t <= 1:
        return 1.0

    def _from_rho(rho: np.ndarray) -> float:
        acc = 0.0
        for lag in range(1, n_t):
            w = 1.0 - float(lag) / float(n_t)
            acc += w * float(rho[lag] if lag < rho.size else 0.0)
        denom = 1.0 + 2.0 * acc
        if not np.isfinite(denom) or denom <= 1e-12:
            return float("nan")
        return float(n_t) / denom

    rho = _normalized_acf_1d(s)
    n_eff = _from_rho(rho)
    if not np.isfinite(n_eff) or n_eff <= 0.0:
        # Exponential fallback from lag-1 of mean-removed B
        x = s - float(np.mean(s))
        g0 = float(np.dot(x, x))
        phi = 0.0
        if g0 > 1e-30 and n_t >= 2:
            phi = float(np.clip(np.dot(x[:-1], x[1:]) / g0, 0.0, 0.999))
        lags = np.arange(n_t, dtype=float)
        rho_exp = phi ** lags
        rho_exp[0] = 1.0
        n_eff = _from_rho(rho_exp)
        if not np.isfinite(n_eff) or n_eff <= 0.0:
            n_eff = float(n_t)
    return float(np.clip(n_eff, 1.0, float(n_t)))


def estimate_error_floor(
    dens: np.ndarray,
    flux_x: Optional[np.ndarray],
    flux_y: Optional[np.ndarray],
    src: Optional[np.ndarray],
    *,
    hx: float,
    hy: float,
    ht: float,
    mask: np.ndarray,
    noise_method: str = DEFAULT_NOISE_ESTIMATE,
    flux_is_fd: bool = False,
) -> Dict[str, Any]:
    """
    Four-term RMS floor with correlation-aware noise.

    Returns dict with E_quad, E_trunc, E_round, E_noise (= E_noise,rms),
    E_floor (= E_floor,rms), noise_method, truncation_status.
    """
    dens = np.asarray(dens, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    ndim_space = dens.ndim - 1
    hy_eff = float(hy) if ndim_space >= 2 else None

    integ_abs = _integrate_spatial(np.abs(dens), hx, hy_eff, mask)
    integ_mean = float(np.mean(np.abs(integ_abs))) if integ_abs.size else 0.0

    # Face flux scale
    flux_scale = 0.0
    if flux_x is not None:
        fx = np.asarray(flux_x, dtype=float)
        if ndim_space == 1:
            flux_scale += float(np.mean(np.abs(fx[..., 0]))) + float(np.mean(np.abs(fx[..., -1])))
        else:
            flux_scale += float(np.mean(np.abs(fx)))
    if flux_y is not None:
        fy = np.asarray(flux_y, dtype=float)
        flux_scale += float(np.mean(np.abs(fy)))

    e_quad = float(EPS_QUAD * (integ_mean + flux_scale))

    # Truncation from higher differences of I(t)
    integ = _integrate_spatial(dens, hx, hy_eff, mask)
    trunc_status = "ok"
    e_trunc = 0.0
    need = TRUNC_ORDER + 2
    if integ.size >= need:
        d_high = _higher_diff(integ, TRUNC_ORDER + 1)
        e_trunc = float(C_TRUNC * (ht ** TRUNC_ORDER) * float(np.mean(np.abs(d_high))))
        # face truncation proxy from flux differences if present
        if flux_x is not None and ndim_space == 1:
            fx = np.asarray(flux_x, dtype=float)
            face_series = fx[..., -1] - fx[..., 0]
            if face_series.size >= need:
                d_f = _higher_diff(face_series, TRUNC_ORDER + 1)
                e_trunc += float(C_TRUNC * (hx ** TRUNC_ORDER) * float(np.mean(np.abs(d_f))))
    else:
        trunc_status = "skipped_short"

    e_round = _roundoff_dt(integ, ht)
    if flux_is_fd and flux_x is not None:
        from moju.monitor.implied_error_estimates import roundoff_derivative_error_scalar

        e_round += float(
            roundoff_derivative_error_scalar(flux_x, hx, deriv_order=1, fd_order=2)
        )

    # --- Noise (correlation-aware) ---
    # σ of realized I(t): spatial correlation is folded into I by the trapezoid
    # sum (empirical form of wᵀCw). Time stencil uses Σ c_k² / h_t².
    sig_I, nprov = _series_noise_sigma(integ, noise_method)
    var_I = float(sig_I) ** 2
    var_dt = var_I * (_dt_stencil_sum_sq() / max(ht, 1e-30) ** 2)

    var_faces = 0.0
    if flux_x is not None:
        fx = np.asarray(flux_x, dtype=float)
        if ndim_space == 1:
            face = fx[..., -1] - fx[..., 0]
            # Use volume face indices when mask is a sub-interval
            m_x = np.any(mask.reshape(mask.shape[0], -1), axis=0) if mask.ndim == 2 else np.any(mask, axis=0)
            idx = np.where(m_x)[0]
            if idx.size:
                face = fx[..., int(idx[-1])] - fx[..., int(idx[0])]
            sig_face, _ = _series_noise_sigma(face, noise_method)
            var_faces += float(sig_face) ** 2
        elif flux_y is not None:
            m2 = np.any(mask, axis=0)
            ys = np.where(np.any(m2, axis=1))[0]
            xs = np.where(np.any(m2, axis=0))[0]
            if ys.size and xs.size:
                sl = (
                    slice(None),
                    slice(int(ys[0]), int(ys[-1]) + 1),
                    slice(int(xs[0]), int(xs[-1]) + 1),
                )
                face = _closed_flux_2d(
                    fx, np.asarray(flux_y, dtype=float), hx, float(hy or 1.0), sl
                )
                sig_face, _ = _series_noise_sigma(face, noise_method)
                var_faces += float(sig_face) ** 2

    var_S = 0.0
    if src is not None:
        S_int = _integrate_spatial(np.asarray(src, dtype=float), hx, hy_eff, mask)
        sig_S, _ = _series_noise_sigma(S_int, noise_method)
        var_S = float(sig_S) ** 2

    e_noise = float(np.sqrt(max(var_dt + var_faces + var_S, 0.0)))
    e_floor = float(max(e_quad + e_trunc + e_round + e_noise, 1.0e-12))
    return {
        "E_quad": e_quad,
        "E_trunc": e_trunc,
        "E_round": e_round,
        "E_noise": e_noise,
        "E_floor": e_floor,
        "noise_method": nprov,
        "truncation_status": trunc_status,
    }


def evaluate_conservation_specs(
    state: Mapping[str, Any],
    specs: Sequence[ConservationSpec],
    constants: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[Dict[str, Any]]]:
    constants = dict(constants or {})
    out: Dict[str, jnp.ndarray] = {}
    budgets: List[Dict[str, Any]] = []
    hx, hy, ht = _spacing(state, constants)
    noise_method = str(constants.get("conservation_noise_estimate", DEFAULT_NOISE_ESTIMATE))
    flux_is_fd = bool(constants.get("conservation_flux_is_fd", False))

    for spec in specs:
        q = str(spec.quantity).strip().lower()
        if q not in _FAILURE_BY_QUANTITY:
            raise ValueError(f"unsupported quantity {spec.quantity!r}")
        dens, fx, fy, src = _resolve_fields(state, q)
        dens, fx, fy, src = _promote_time(dens, fx, fy, src)
        ndim_space = dens.ndim - 1
        if ndim_space not in (1, 2):
            raise ValueError(
                f"conservation supports 1D or 2D rectangular volumes; got spatial ndim={ndim_space}"
            )
        mask = _volume_mask(dens.shape, spec.volume)
        vol_id = _volume_id(spec.volume)
        sl = _volume_slices(dens.shape, spec.volume)

        hy_eff = hy if ndim_space >= 2 else None
        integ = _integrate_spatial(dens, hx, hy_eff, mask)
        d_dt = _dt_central(integ, ht)

        surface = np.zeros_like(d_dt)
        if ndim_space == 1 and fx is not None:
            surface = _face_flux_1d(fx, mask)
        elif ndim_space == 2:
            if fx is None:
                fx = np.zeros_like(dens)
            if fy is None:
                fy = np.zeros_like(dens)
            surface = _closed_flux_2d(fx, fy, hx, float(hy or 1.0), sl)

        source_int = np.zeros_like(d_dt)
        if src is not None:
            source_int = _integrate_spatial(np.asarray(src, dtype=float), hx, hy_eff, mask)

        imbalance_t = d_dt + surface - source_int
        t_rms = float(np.sqrt(np.mean(imbalance_t**2))) if imbalance_t.size else 0.0
        t_mean = float(np.abs(np.mean(imbalance_t))) if imbalance_t.size else 0.0
        n_eff = _n_eff_from_series(imbalance_t) if imbalance_t.size else 1.0

        floor_info = estimate_error_floor(
            dens,
            fx,
            fy,
            src,
            hx=hx,
            hy=float(hy or 0.0),
            ht=ht,
            mask=mask,
            noise_method=noise_method,
            flux_is_fd=flux_is_fd,
        )
        e_quad = float(floor_info["E_quad"])
        e_trunc = float(floor_info["E_trunc"])
        e_round = float(floor_info["E_round"])
        e_noise_rms = float(floor_info["E_noise"])
        e_floor_rms = float(floor_info["E_floor"])
        if "conservation_error_floor" in constants:
            e_floor_rms = float(constants["conservation_error_floor"])
            # Keep systematic shares when overriding total RMS floor.
            e_noise_rms = max(e_floor_rms - (e_quad + e_trunc + e_round), 0.0)

        e_noise_mean = float(e_noise_rms / max(np.sqrt(n_eff), 1e-30))
        e_sys = float(e_quad + e_trunc + e_round)
        e_floor_mean = float(max(e_sys + e_noise_mean, 1.0e-12))
        e_floor_rms = float(max(e_sys + e_noise_rms, 1.0e-12)) if "conservation_error_floor" not in constants else e_floor_rms

        # Report ratios vs full floors (3H / diagnostics; v2-compatible).
        ratio_rms = float(abs(t_rms) / max(e_floor_rms, 1.0e-12))
        ratio_mean = float(abs(t_mean) / max(e_floor_mean, 1.0e-12))

        # v3 flag: 3*E_sys + κ_s*E_noise per check (MT correction on noise only).
        thresh_rms = float(KAPPA * e_sys + KAPPA_SIDAK * e_noise_rms)
        thresh_mean = float(KAPPA * e_sys + KAPPA_SIDAK * e_noise_mean)
        flag_rms = bool(abs(t_rms) + 1e-12 >= thresh_rms)
        flag_mean = bool(abs(t_mean) + 1e-12 >= thresh_mean)
        flagged = bool(flag_rms or flag_mean)

        # κ-normalized residual so scale_k=1 High-cut at KAPPA matches flagged.
        r_rms_eff = float(abs(t_rms) / max(thresh_rms / KAPPA, 1.0e-30))
        r_mean_eff = float(abs(t_mean) / max(thresh_mean / KAPPA, 1.0e-30))
        ratio = float(max(r_rms_eff, r_mean_eff))

        flat_tail = spec.name or f"{q}/{vol_id}"
        out[flat_tail] = jnp.asarray([ratio], dtype=float)
        budgets.append(
            {
                "quantity": q,
                "volume_id": vol_id,
                "ndim": int(ndim_space),
                "imbalance": t_rms,
                "imbalance_mean": t_mean,
                "error_floor": e_floor_rms,
                "error_floor_mean": e_floor_mean,
                "E_sys": e_sys,
                "threshold_rms": thresh_rms,
                "threshold_mean": thresh_mean,
                "ratio": ratio,
                "ratio_rms": ratio_rms,
                "ratio_mean": ratio_mean,
                "n_eff": float(n_eff),
                "flagged": flagged,
                "flag_rms": flag_rms,
                "flag_mean": flag_mean,
                "failure_type": _FAILURE_BY_QUANTITY[q],
                "kappa": KAPPA,
                "kappa_sidak": KAPPA_SIDAK,
                "residual_key": f"conservation/{flat_tail}",
                "floor_quad": e_quad,
                "floor_trunc": e_trunc,
                "floor_round": e_round,
                "floor_noise": e_noise_rms,
                "floor_noise_mean": e_noise_mean,
                "noise_method": floor_info["noise_method"],
                "truncation_status": floor_info["truncation_status"],
            }
        )
    return out, budgets


def attach_conservation_residuals(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    conservation_specs: Optional[Sequence[Any]] = None,
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    specs = [_coerce(s) for s in (conservation_specs or [])]
    if not specs:
        return []
    cmap, budgets = evaluate_conservation_specs(state, specs, constants)
    if cmap:
        residuals["conservation"] = cmap
    return budgets


def _coerce(spec: Any) -> ConservationSpec:
    if isinstance(spec, ConservationSpec):
        return spec
    if isinstance(spec, Mapping):
        return ConservationSpec(
            quantity=str(spec["quantity"]),
            volume=spec.get("volume", "global"),
            law_hints=spec.get("law_hints"),
            name=spec.get("name"),
        )
    raise TypeError(f"unsupported ConservationSpec: {type(spec).__name__}")


__all__ = [
    "ConservationSpec",
    "KAPPA",
    "KAPPA_SIDAK",
    "FAILURE_MASS",
    "FAILURE_MOMENTUM",
    "FAILURE_ENERGY",
    "estimate_error_floor",
    "estimate_noise_term",
    "evaluate_conservation_specs",
    "attach_conservation_residuals",
]
