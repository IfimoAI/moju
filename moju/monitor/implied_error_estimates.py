"""
Per-point implied-parameter error half-widths (Moju 2.6.0, opt-in).

Truncation probe: Richardson at FD order ``p`` with spacings ``h``, ``2h``, ``4h``
(see ``docs/design/2.6.0-plan.md``). Roundoff uses machine epsilon of the field dtype.

§1b: windowed-median convergence ratio and graded reliability
(``clean`` / ``inflated`` / ``unreliable``) with GCI-style safety factors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from moju.monitor.fd_stencils import (
    DEFAULT_FD_ORDER,
    fornberg_weights,
    validate_fd_order,
)

TRUNCATION_PROBE_H2H4H = "richardson_h_2h_4h"
TRUNCATION_PROBE_NONE = "none"

# §1b graded reliability (int codes; higher = better when combining with min)
RELIABILITY_UNRELIABLE = 0
RELIABILITY_INFLATED = 1
RELIABILITY_CLEAN = 2
RELIABILITY_NAMES = {
    RELIABILITY_UNRELIABLE: "unreliable",
    RELIABILITY_INFLATED: "inflated",
    RELIABILITY_CLEAN: "clean",
}

WINDOW_SIZE_DEFAULT = 5
WINDOW_MIN_FINITE = 3
SAFETY_FACTOR_CLEAN = 1.25
SAFETY_FACTOR_INFLATED = 3.0
RELIABILITY_RULE = "windowed_median_gci"


@dataclass
class ImpliedErrorEstimate:
    """Implied value with half-width ``Y`` and graded reliability."""

    value: Any
    error_half_width: Any
    truncation_reliable: Any  # True iff reliability == clean (compat)
    reliability: Any = None  # int codes: 0 unreliable / 1 inflated / 2 clean
    error_provenance: Dict[str, Any] = field(default_factory=dict)


def dtype_machine_eps(dtype: Any) -> float:
    """Machine epsilon for float32 / float64 field dtypes (plan § Shared concepts)."""
    dt = np.dtype(jnp.dtype(dtype))
    if dt == np.dtype(np.float32):
        return float(2.0**-23)
    if dt == np.dtype(np.float64):
        return float(2.0**-52)
    return float(2.0**-52)


def central_stencil_l1(deriv_order: int, fd_order: int) -> float:
    """``Σ|c_k|`` for a centred Fornberg stencil of formal order ``fd_order`` (unit spacing)."""
    order = validate_fd_order(fd_order)
    half = order // 2
    xs = [float(i) for i in range(-half, half + 1)]
    w = fornberg_weights(0.0, xs, int(deriv_order))[int(deriv_order)]
    return float(sum(abs(float(c)) for c in w))


def central_stencil_l1_over_h(
    *,
    deriv_order: int,
    fd_order: int,
    h: float,
) -> float:
    """``Σ|c_k| / h^{deriv_order}`` for a centred Fornberg stencil."""
    return central_stencil_l1(deriv_order, fd_order) / (float(h) ** int(deriv_order))


def strided_diff_uniform(
    values: Any,
    h: float,
    *,
    stride: int,
    deriv_order: int,
    fd_order: int = DEFAULT_FD_ORDER,
    axis: int = -1,
    periodic: bool = False,
) -> jnp.ndarray:
    """
    Apply a centred order-``fd_order`` stencil at spacing ``stride * h`` along ``axis``.

    Non-periodic points whose ``4h``/``2h``/``h`` support would leave the grid are set to NaN
    (no extrapolation). Periodic axes wrap.
    """
    order = validate_fd_order(fd_order)
    half = order // 2
    xs = [float(i) for i in range(-half, half + 1)]
    w = fornberg_weights(0.0, xs, int(deriv_order))[int(deriv_order)]
    H = float(stride) * float(h)
    u = jnp.moveaxis(jnp.asarray(values), axis, -1)
    n = int(u.shape[-1])
    idx = jnp.arange(n)
    out = jnp.zeros_like(u)
    for k, wk in zip(range(-half, half + 1), w):
        wk_f = float(wk)
        if periodic:
            out = out + wk_f * u[..., (idx + k * int(stride)) % n]
        else:
            j = idx + k * int(stride)
            valid = (j >= 0) & (j < n)
            # Append a NaN column and gather out-of-range indices there.
            up = jnp.concatenate(
                [u, jnp.full(u.shape[:-1] + (1,), jnp.nan, dtype=u.dtype)],
                axis=-1,
            )
            out = out + wk_f * up[..., jnp.where(valid, j, n)]
    out = out / (H ** int(deriv_order))
    if not periodic:
        band = half * int(stride)
        mask = (idx >= band) & (idx <= n - 1 - band)
        out = jnp.where(mask, out, jnp.nan)
    return jnp.moveaxis(out, -1, axis)


def _normalize_axes(ndim: int, axes: Sequence[int]) -> Tuple[int, ...]:
    out = []
    for a in axes:
        ax = int(a) % ndim
        if ax not in out:
            out.append(ax)
    return tuple(out)


def windowed_nanmedian(
    values: Any,
    axes: Sequence[int],
    *,
    window: int = WINDOW_SIZE_DEFAULT,
    min_count: int = WINDOW_MIN_FINITE,
    periodic: bool = False,
    periodic_axes: Optional[Sequence[int]] = None,
) -> jnp.ndarray:
    """
    Local nanmedian of ``values`` over a centred window of size ``window`` on ``axes``.

    Non-periodic edges use only in-domain samples (out-of-range shifts contribute NaN).
    Requires at least ``min_count`` finite samples; otherwise returns NaN.
    """
    a = jnp.asarray(values)
    if a.ndim == 0:
        return a
    w = int(window)
    if w < 1 or w % 2 == 0:
        raise ValueError(f"window must be a positive odd int, got {window}")
    half = w // 2
    axes_n = _normalize_axes(a.ndim, axes)
    if periodic_axes is None:
        per_set = set(axes_n) if periodic else set()
    else:
        per_set = set(_normalize_axes(a.ndim, periodic_axes))

    # Build list of offset tuples on the window axes.
    # For one axis: offsets in [-half, half]; for two: Cartesian product.
    from itertools import product

    ranges = [range(-half, half + 1) for _ in axes_n]
    offset_lists = list(product(*ranges))

    stacked = []
    for offsets in offset_lists:
        shifted = a
        for ax, off in zip(axes_n, offsets):
            if off == 0:
                continue
            if ax in per_set:
                # roll(-off)[i] == a[i+off]
                shifted = jnp.roll(shifted, -int(off), axis=ax)
            else:
                n = shifted.shape[ax]
                idx = jnp.arange(n)
                src = idx + int(off)
                valid = (src >= 0) & (src < n)
                # move axis to end for gather
                moved = jnp.moveaxis(shifted, ax, -1)
                pad = jnp.concatenate(
                    [moved, jnp.full(moved.shape[:-1] + (1,), jnp.nan, dtype=moved.dtype)],
                    axis=-1,
                )
                gathered = pad[..., jnp.where(valid, src, n)]
                shifted = jnp.moveaxis(gathered, -1, ax)
        stacked.append(shifted)

    stack = jnp.stack(stacked, axis=0)
    finite = jnp.isfinite(stack)
    count = jnp.sum(finite.astype(stack.dtype), axis=0)
    # nanmedian via sorting: replace nan with +inf, sort, pick middle of finite
    fill = jnp.where(finite, stack, jnp.nan)
    # jnp.nanmedian available in recent jax
    med = jnp.nanmedian(fill, axis=0)
    return jnp.where(count >= float(min_count), med, jnp.nan)


def classify_windowed_reliability(
    r_point: Any,
    *,
    fd_order: int,
    levels_finite: Any,
    window_axes: Sequence[int],
    window: int = WINDOW_SIZE_DEFAULT,
    periodic: bool = False,
    periodic_axes: Optional[Sequence[int]] = None,
) -> jnp.ndarray:
    """
    Grade reliability from windowed median of the three-level ratio ``r``.

    Returns int codes: unreliable=0, inflated=1, clean=2.
    """
    p = float(validate_fd_order(fd_order))
    lo = 2.0 ** (p - 1.0)
    hi = 2.0 ** (p + 1.0)
    base = jnp.asarray(levels_finite, dtype=bool)
    r_win = windowed_nanmedian(
        r_point,
        window_axes,
        window=window,
        min_count=WINDOW_MIN_FINITE,
        periodic=periodic,
        periodic_axes=periodic_axes,
    )
    # Short axes (e.g. nt=17 with 4h): window may have <3 finite samples.
    # Fall back to the centre pointwise r when levels fit and r is finite so
    # the only 4h-eligible points are not discarded wholesale.
    r_c = jnp.asarray(r_point)
    # Prefer windowed median; fall back to centre r on short axes (<3 finite).
    r_use = jnp.where(
        jnp.isfinite(r_win),
        r_win,
        jnp.where(base & jnp.isfinite(r_c), r_c, jnp.nan),
    )
    in_band = lambda rr: jnp.isfinite(rr) & (rr >= lo) & (rr <= hi)
    # Clean if the windowed ratio supports formal order, or the centre point
    # itself does (preserves sparse analytic in-band points that a noisy
    # neighbourhood median would otherwise demote to inflated).
    clean = base & (in_band(r_use) | in_band(r_c))
    unreliable = (~base) | (~(jnp.isfinite(r_use) | jnp.isfinite(r_c)))
    codes = jnp.where(
        unreliable,
        jnp.int8(RELIABILITY_UNRELIABLE),
        jnp.where(
            clean,
            jnp.int8(RELIABILITY_CLEAN),
            jnp.int8(RELIABILITY_INFLATED),
        ),
    )
    return codes


def apply_reliability_safety(
    y_raw: Any,
    reliability: Any,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Apply §1b safety factors; ``truncation_reliable`` is clean-only."""
    y0 = jnp.asarray(y_raw)
    rel = jnp.asarray(reliability)
    y = jnp.where(
        rel == RELIABILITY_CLEAN,
        SAFETY_FACTOR_CLEAN * y0,
        jnp.where(rel == RELIABILITY_INFLATED, SAFETY_FACTOR_INFLATED * y0, jnp.nan),
    )
    # Preserve non-finite raw as non-finite after scale when clean/inflated
    y = jnp.where(jnp.isfinite(y0) | (rel == RELIABILITY_UNRELIABLE), y, jnp.nan)
    trunc = rel == RELIABILITY_CLEAN
    return y, trunc


def combine_reliability(*codes: Any) -> jnp.ndarray:
    """Pointwise minimum code across channels (unreliable wins)."""
    out = jnp.asarray(codes[0], dtype=jnp.int8)
    for c in codes[1:]:
        out = jnp.minimum(out, jnp.asarray(c, dtype=jnp.int8))
    return out


def reliability_provenance() -> Dict[str, Any]:
    return {
        "reliability_rule": RELIABILITY_RULE,
        "window_size": WINDOW_SIZE_DEFAULT,
        "safety_factor_clean": SAFETY_FACTOR_CLEAN,
        "safety_factor_inflated": SAFETY_FACTOR_INFLATED,
    }


def richardson_truncation_and_reliability(
    d_h: Any,
    d_2h: Any,
    d_4h: Any,
    *,
    fd_order: int,
    window_axes: Optional[Sequence[int]] = None,
    window: int = WINDOW_SIZE_DEFAULT,
    periodic: bool = False,
    periodic_axes: Optional[Sequence[int]] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    ``E_trunc = |D_h - D_2h| / (2^p - 1)`` and graded reliability codes (§1b).

    Windowed median of ``r = |D_2h - D_4h| / |D_h - D_2h|`` is tested against
    ``[2^{p-1}, 2^{p+1}]``. Returns ``(e_trunc, reliability_codes)`` with codes
    unreliable=0 / inflated=1 / clean=2. Points where the ``4h`` stencil did not
    fit (NaN ``D_4h``) are unreliable.
    """
    p = float(validate_fd_order(fd_order))
    dh = jnp.asarray(d_h)
    d2 = jnp.asarray(d_2h)
    d4 = jnp.asarray(d_4h)
    denom = (2.0**p) - 1.0
    diff_h_2h = jnp.abs(dh - d2)
    e_trunc = diff_h_2h / denom
    diff_2h_4h = jnp.abs(d2 - d4)
    r = jnp.where(diff_h_2h > 0.0, diff_2h_4h / diff_h_2h, jnp.nan)
    levels_finite = jnp.isfinite(dh) & jnp.isfinite(d2) & jnp.isfinite(d4)
    e_trunc = jnp.where(jnp.isfinite(dh) & jnp.isfinite(d2), e_trunc, jnp.nan)
    if window_axes is None:
        # Default: window over all axes of the field.
        window_axes = tuple(range(dh.ndim))
    codes = classify_windowed_reliability(
        r,
        fd_order=int(p),
        levels_finite=levels_finite,
        window_axes=window_axes,
        window=window,
        periodic=periodic,
        periodic_axes=periodic_axes,
    )
    return e_trunc, codes


def roundoff_derivative_error_scalar(
    values: Any,
    h: float,
    *,
    deriv_order: int,
    fd_order: int,
) -> float:
    """``ε · max|u| · Σ|c_k|/h^m`` as a Python float."""
    u = jnp.asarray(values)
    eps = dtype_machine_eps(u.dtype)
    coeff = central_stencil_l1_over_h(
        deriv_order=deriv_order, fd_order=fd_order, h=h
    )
    return float(eps * float(jnp.max(jnp.abs(u))) * coeff)


def probe_derivative_channel(
    field: Any,
    h: float,
    *,
    deriv_order: int,
    fd_order: int = DEFAULT_FD_ORDER,
    axis: int = -1,
    periodic: bool = False,
    window_axes: Optional[Sequence[int]] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Return ``(D_h, E_deriv, reliability_codes)`` for one derivative channel.

    ``E_deriv = E_trunc + E_round``. Reliability uses §1b windowed median along
    ``window_axes`` (default: the differentiation ``axis`` only).
    """
    order = validate_fd_order(fd_order)
    d_h = strided_diff_uniform(
        field,
        h,
        stride=1,
        deriv_order=deriv_order,
        fd_order=order,
        axis=axis,
        periodic=periodic,
    )
    d_2h = strided_diff_uniform(
        field,
        h,
        stride=2,
        deriv_order=deriv_order,
        fd_order=order,
        axis=axis,
        periodic=periodic,
    )
    d_4h = strided_diff_uniform(
        field,
        h,
        stride=4,
        deriv_order=deriv_order,
        fd_order=order,
        axis=axis,
        periodic=periodic,
    )
    ax = int(axis) % jnp.asarray(field).ndim
    w_axes = (ax,) if window_axes is None else tuple(window_axes)
    per_axes = (ax,) if periodic else ()
    e_trunc, reliability = richardson_truncation_and_reliability(
        d_h,
        d_2h,
        d_4h,
        fd_order=order,
        window_axes=w_axes,
        periodic=periodic,
        periodic_axes=per_axes,
    )
    e_round = roundoff_derivative_error_scalar(
        field, h, deriv_order=deriv_order, fd_order=order
    )
    e_deriv = e_trunc + e_round
    return d_h, e_deriv, reliability


def propagate_quotient_error(
    num: Any,
    den: Any,
    d_num: Any,
    d_den: Any,
    *,
    eps_d: float = 1e-30,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``ν̃ = num/den``, ``Y = (|d_num|·|den| + |num|·|d_den|) / (|den|² + eps_d)``."""
    n = jnp.asarray(num)
    d = jnp.asarray(den)
    dn = jnp.asarray(d_num)
    dd = jnp.asarray(d_den)
    value = n / d
    y = (jnp.abs(dn) * jnp.abs(d) + jnp.abs(n) * jnp.abs(dd)) / (d * d + eps_d)
    return value, y


def propagate_lsq_scalar_error(
    rhs: Any,
    basis: Any,
    d_rhs: Any,
    d_basis: Any,
    *,
    eps_d: float = 1e-30,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Pointwise LSQ ``β = (r·b)/(b·b)`` on the last axis with absolute perturbations.
    """
    r = jnp.asarray(rhs)
    b = jnp.asarray(basis)
    dr = jnp.asarray(d_rhs)
    db = jnp.asarray(d_basis)
    if dr.ndim == r.ndim - 1:
        dr = dr[..., None]
    if db.ndim == b.ndim - 1:
        db = db[..., None]
    N = jnp.sum(r * b, axis=-1)
    D = jnp.sum(b * b, axis=-1)
    dN = jnp.sum(jnp.abs(dr) * jnp.abs(b) + jnp.abs(r) * jnp.abs(db), axis=-1)
    dD = jnp.sum(2.0 * jnp.abs(b) * jnp.abs(db), axis=-1)
    value = N / (D + eps_d)
    y = (dN * jnp.abs(D) + jnp.abs(N) * dD) / (D * D + eps_d)
    return value, y


def _uniform_spacing_1d(coord: Any) -> Optional[float]:
    c = jnp.asarray(coord).reshape(-1)
    if c.size < 2:
        return None
    d = jnp.diff(c)
    # Allow endpoint-excluded periodic grids (constant positive spacing).
    if not bool(jnp.all(jnp.isfinite(d))):
        return None
    h = float(jnp.mean(d))
    if h == 0.0:
        return None
    # Float32 linspace can jitter at ~eps·range; keep a dtype-aware relative tol.
    eps = dtype_machine_eps(c.dtype)
    tol = max(1e-6 * abs(h), 32.0 * eps * max(abs(float(c[-1] - c[0])), abs(h)))
    if float(jnp.max(jnp.abs(d - h))) > tol:
        return None
    return abs(h)


def _path_a_channel_error(arr: Any) -> jnp.ndarray:
    """Float noise only when an analytic/supplied derivative has no FD probe."""
    a = jnp.asarray(arr)
    eps = dtype_machine_eps(a.dtype)
    scale = float(jnp.max(jnp.where(jnp.isfinite(a), jnp.abs(a), 0.0)))
    return jnp.full(a.shape, eps * max(scale, 1.0), dtype=a.dtype)


def _estimate_fourier(
    state: Mapping[str, Any],
    *,
    fd_order: int,
    periodic: bool,
) -> Optional[ImpliedErrorEstimate]:
    T = state.get("T")
    x = state.get("x")
    t = state.get("t")
    if T is None or x is None:
        return None
    T_a = jnp.asarray(T)
    order = validate_fd_order(fd_order)
    prov = {
        "truncation_probe": TRUNCATION_PROBE_H2H4H,
        "fd_order": order,
        "dtype_eps": dtype_machine_eps(T_a.dtype),
        "formula": "quotient_richardson_h_2h_plus_roundoff",
    }

    # Prefer FD probes from the primitive field when a time axis is present.
    if T_a.ndim >= 2 and t is not None:
        x_a = jnp.asarray(x).reshape(-1)
        t_a = jnp.asarray(t).reshape(-1)
        hx = _uniform_spacing_1d(x_a)
        ht = _uniform_spacing_1d(t_a)
        if hx is None or ht is None:
            return None
        if T_a.shape[0] != t_a.size or T_a.shape[-1] != x_a.size:
            # Try (nx, nt) layout — require (nt, nx)
            if T_a.shape[-1] == t_a.size and T_a.shape[0] == x_a.size:
                T_a = jnp.moveaxis(T_a, 0, -1)  # not enough; skip awkward layouts
            if T_a.shape[0] != t_a.size or T_a.shape[-1] != x_a.size:
                return None
        T_xx, e_xx, rel_xx = probe_derivative_channel(
            T_a, hx, deriv_order=2, fd_order=order, axis=-1, periodic=periodic
        )
        # Time axis is never treated as periodic here.
        T_t_s = state.get("T_t")
        use_supplied_time = (
            T_t_s is not None
            and bool(state.get("implied_error_path_a_time", False))
        )
        if use_supplied_time:
            T_t = jnp.asarray(T_t_s)
            e_t = _path_a_channel_error(T_t)
            rel_t = jnp.full(T_t.shape, RELIABILITY_CLEAN, dtype=jnp.int8)
            prov["truncation_probe_time"] = TRUNCATION_PROBE_NONE
        else:
            T_t, e_t, rel_t = probe_derivative_channel(
                T_a, ht, deriv_order=1, fd_order=order, axis=0, periodic=False
            )
        value, y_raw = propagate_quotient_error(T_t, T_xx, e_t, e_xx)
        rel = combine_reliability(rel_xx, rel_t)
        y, trunc = apply_reliability_safety(y_raw, rel)
        prov.update(reliability_provenance())
        return ImpliedErrorEstimate(
            value=value,
            error_half_width=y,
            truncation_reliable=trunc,
            reliability=rel,
            error_provenance=prov,
        )

    # Path A: supplied derivatives only.
    T_t = state.get("T_t")
    T_lap = state.get("T_laplacian")
    if T_t is None or T_lap is None:
        return None
    T_t_a = jnp.asarray(T_t)
    T_lap_a = jnp.asarray(T_lap)
    value, y_raw = propagate_quotient_error(
        T_t_a, T_lap_a, _path_a_channel_error(T_t_a), _path_a_channel_error(T_lap_a)
    )
    prov["truncation_probe"] = TRUNCATION_PROBE_NONE
    rel = jnp.full(jnp.asarray(value).shape, RELIABILITY_CLEAN, dtype=jnp.int8)
    y, trunc = apply_reliability_safety(y_raw, rel)
    prov.update(reliability_provenance())
    return ImpliedErrorEstimate(
        value=value,
        error_half_width=y,
        truncation_reliable=trunc,
        reliability=rel,
        error_provenance=prov,
    )


def _estimate_burgers(
    state: Mapping[str, Any],
    *,
    fd_order: int,
    periodic: bool,
) -> Optional[ImpliedErrorEstimate]:
    u = state.get("u")
    x = state.get("x")
    t = state.get("t")
    if u is None or x is None or t is None:
        return None
    u_a = jnp.asarray(u)
    if u_a.ndim >= 1 and u_a.shape[-1] == 1:
        u_s = u_a[..., 0]
    else:
        u_s = u_a
    x_a = jnp.asarray(x).reshape(-1)
    t_a = jnp.asarray(t).reshape(-1)
    hx = _uniform_spacing_1d(x_a)
    ht = _uniform_spacing_1d(t_a)
    if hx is None or ht is None:
        return None
    if u_s.ndim != 2 or u_s.shape[0] != t_a.size or u_s.shape[1] != x_a.size:
        return None
    order = validate_fd_order(fd_order)
    u_x, e_x, rel_x = probe_derivative_channel(
        u_s, hx, deriv_order=1, fd_order=order, axis=-1, periodic=periodic
    )
    u_xx, e_xx, rel_xx = probe_derivative_channel(
        u_s, hx, deriv_order=2, fd_order=order, axis=-1, periodic=periodic
    )
    u_t, e_t, rel_t = probe_derivative_channel(
        u_s, ht, deriv_order=1, fd_order=order, axis=0, periodic=False
    )
    eps = dtype_machine_eps(u_s.dtype)
    e_u = eps * float(jnp.max(jnp.abs(u_s)))
    adv = u_s * u_x
    e_adv = jnp.abs(u_s) * e_x + jnp.abs(u_x) * e_u
    rhs = u_t + adv
    e_rhs = e_t + e_adv
    value, y_raw = propagate_lsq_scalar_error(
        rhs[..., None], u_xx[..., None], e_rhs[..., None], e_xx[..., None]
    )
    rel = combine_reliability(rel_x, rel_xx, rel_t)
    y, trunc = apply_reliability_safety(y_raw, rel)
    return ImpliedErrorEstimate(
        value=value,
        error_half_width=y,
        truncation_reliable=trunc,
        reliability=rel,
        error_provenance={
            "truncation_probe": TRUNCATION_PROBE_H2H4H,
            "fd_order": order,
            "dtype_eps": eps,
            "formula": "lsq_richardson_h_2h_plus_roundoff",
            **reliability_provenance(),
        },
    )


def _estimate_ns_mu(
    state: Mapping[str, Any],
    constants: Mapping[str, Any],
    *,
    fd_order: int,
    periodic: bool,
    include_advection: bool,
) -> Optional[ImpliedErrorEstimate]:
    """
    2D NS/Stokes μ̃ via LSQ with spatial Richardson probes.

    Expects ``u[..., 2]``, ``p``, 1D ``x``/``y`` (or meshgrid ``X``/``Y`` with
    indexing='ij'), and supplied ``u_t`` (Path A time: ``truncation_probe_time=none``).
    """
    u = state.get("u")
    p = state.get("p")
    x = state.get("x")
    y = state.get("y")
    u_t_a = state.get("u_t")
    if u is None or p is None or x is None or y is None or u_t_a is None:
        return None
    u_a = jnp.asarray(u)
    p_a = jnp.asarray(p)
    u_t = jnp.asarray(u_t_a)
    if u_a.ndim != 3 or u_a.shape[-1] < 2 or p_a.ndim != 2:
        return None
    X = jnp.asarray(x)
    Y = jnp.asarray(y)
    if X.ndim == 2 and Y.ndim == 2:
        x_line = X[:, 0]
        y_line = Y[0, :]
    else:
        x_line = X.reshape(-1)
        y_line = Y.reshape(-1)
    hx = _uniform_spacing_1d(x_line)
    hy = _uniform_spacing_1d(y_line)
    if hx is None or hy is None:
        return None
    if u_a.shape[0] != x_line.size or u_a.shape[1] != y_line.size:
        return None

    order = validate_fd_order(fd_order)
    ax_x, ax_y = 0, 1
    u0 = u_a[..., 0]
    u1 = u_a[..., 1]

    def _levels(uc: Any, h: float, axis: int, deriv: int) -> Tuple[Any, Any, Any]:
        return tuple(
            strided_diff_uniform(
                uc,
                h,
                stride=s,
                deriv_order=deriv,
                fd_order=order,
                axis=axis,
                periodic=periodic,
            )
            for s in (1, 2, 4)
        )

    def _lap_levels(uc: Any) -> Tuple[Any, Any, Any]:
        xx = _levels(uc, hx, ax_x, 2)
        yy = _levels(uc, hy, ax_y, 2)
        return tuple(a + b for a, b in zip(xx, yy))

    L0 = _lap_levels(u0)
    L1 = _lap_levels(u1)
    spat = (ax_x, ax_y)
    per_ax = spat if periodic else ()
    eL0, rL0 = richardson_truncation_and_reliability(
        *L0, fd_order=order, window_axes=spat, periodic=periodic, periodic_axes=per_ax
    )
    eL1, rL1 = richardson_truncation_and_reliability(
        *L1, fd_order=order, window_axes=spat, periodic=periodic, periodic_axes=per_ax
    )
    eL0 = (
        eL0
        + roundoff_derivative_error_scalar(u0, hx, deriv_order=2, fd_order=order)
        + roundoff_derivative_error_scalar(u0, hy, deriv_order=2, fd_order=order)
    )
    eL1 = (
        eL1
        + roundoff_derivative_error_scalar(u1, hx, deriv_order=2, fd_order=order)
        + roundoff_derivative_error_scalar(u1, hy, deriv_order=2, fd_order=order)
    )

    g0x = _levels(u0, hx, ax_x, 1)
    g0y = _levels(u0, hy, ax_y, 1)
    g1x = _levels(u1, hx, ax_x, 1)
    g1y = _levels(u1, hy, ax_y, 1)
    eg0x, rg0x = richardson_truncation_and_reliability(
        *g0x, fd_order=order, window_axes=(ax_x,), periodic=periodic, periodic_axes=(ax_x,) if periodic else ()
    )
    eg0y, rg0y = richardson_truncation_and_reliability(
        *g0y, fd_order=order, window_axes=(ax_y,), periodic=periodic, periodic_axes=(ax_y,) if periodic else ()
    )
    eg1x, rg1x = richardson_truncation_and_reliability(
        *g1x, fd_order=order, window_axes=(ax_x,), periodic=periodic, periodic_axes=(ax_x,) if periodic else ()
    )
    eg1y, rg1y = richardson_truncation_and_reliability(
        *g1y, fd_order=order, window_axes=(ax_y,), periodic=periodic, periodic_axes=(ax_y,) if periodic else ()
    )
    eg0x = eg0x + roundoff_derivative_error_scalar(u0, hx, deriv_order=1, fd_order=order)
    eg0y = eg0y + roundoff_derivative_error_scalar(u0, hy, deriv_order=1, fd_order=order)
    eg1x = eg1x + roundoff_derivative_error_scalar(u1, hx, deriv_order=1, fd_order=order)
    eg1y = eg1y + roundoff_derivative_error_scalar(u1, hy, deriv_order=1, fd_order=order)

    px = _levels(p_a, hx, ax_x, 1)
    py = _levels(p_a, hy, ax_y, 1)
    epx, rpx = richardson_truncation_and_reliability(
        *px, fd_order=order, window_axes=(ax_x,), periodic=periodic, periodic_axes=(ax_x,) if periodic else ()
    )
    epy, rpy = richardson_truncation_and_reliability(
        *py, fd_order=order, window_axes=(ax_y,), periodic=periodic, periodic_axes=(ax_y,) if periodic else ()
    )
    epx = epx + roundoff_derivative_error_scalar(p_a, hx, deriv_order=1, fd_order=order)
    epy = epy + roundoff_derivative_error_scalar(p_a, hy, deriv_order=1, fd_order=order)

    e_ut = _path_a_channel_error(u_t)
    eu = dtype_machine_eps(u_a.dtype) * float(jnp.max(jnp.abs(u_a)))

    if include_advection:
        adv = jnp.stack(
            [u0 * g0x[0] + u1 * g0y[0], u0 * g1x[0] + u1 * g1y[0]], axis=-1
        )
        e_adv = jnp.stack(
            [
                jnp.abs(u0) * eg0x
                + jnp.abs(g0x[0]) * eu
                + jnp.abs(u1) * eg0y
                + jnp.abs(g0y[0]) * eu,
                jnp.abs(u0) * eg1x
                + jnp.abs(g1x[0]) * eu
                + jnp.abs(u1) * eg1y
                + jnp.abs(g1y[0]) * eu,
            ],
            axis=-1,
        )
        reliable_adv = combine_reliability(rg0x, rg0y, rg1x, rg1y)
    else:
        adv = jnp.zeros_like(u_t)
        e_adv = jnp.zeros_like(u_t)
        reliable_adv = jnp.full(u0.shape, RELIABILITY_CLEAN, dtype=jnp.int8)

    rhs = u_t + adv + jnp.stack([px[0], py[0]], axis=-1)
    e_rhs = e_ut + e_adv + jnp.stack([epx, epy], axis=-1)
    f = state.get("f")
    if f is not None:
        f_a = jnp.asarray(f)
        rhs = rhs - f_a
        e_rhs = e_rhs + _path_a_channel_error(f_a)

    lap = jnp.stack([L0[0], L1[0]], axis=-1)
    e_lap = jnp.stack([eL0, eL1], axis=-1)
    value_star, y_star = propagate_lsq_scalar_error(rhs, lap, e_rhs, e_lap)
    rho = constants.get("rho", state.get("rho", 1.0))
    U = constants.get("U", state.get("U", 1.0))
    Lref = constants.get("L", state.get("L", 1.0))
    scale = float(rho) * float(U) * float(Lref)
    value = value_star * scale
    y_raw = y_star * abs(scale)
    rel = combine_reliability(rL0, rL1, rpx, rpy, reliable_adv)
    y, trunc = apply_reliability_safety(y_raw, rel)
    return ImpliedErrorEstimate(
        value=value,
        error_half_width=y,
        truncation_reliable=trunc,
        reliability=rel,
        error_provenance={
            "truncation_probe": TRUNCATION_PROBE_H2H4H,
            "fd_order": order,
            "dtype_eps": dtype_machine_eps(u_a.dtype),
            "formula": "lsq_richardson_h_2h_plus_roundoff",
            "truncation_probe_time": TRUNCATION_PROBE_NONE,
            **reliability_provenance(),
        },
    )


def estimate_implied_error(
    state: Mapping[str, Any],
    constants: Mapping[str, Any],
    *,
    law_name: str,
    fd_order: int = DEFAULT_FD_ORDER,
    periodic: bool = False,
) -> Optional[ImpliedErrorEstimate]:
    """
    Opt-in free function: implied parameter ± ``Y`` for a registry law name.

    Uses Richardson ``h/2h/4h`` probes on primitive fields when coordinates are
    present; otherwise Path-A float-noise propagation with
    ``truncation_probe=\"none\"``.
    """
    name = str(law_name).strip()
    order = validate_fd_order(fd_order)
    if name == "fourier_conduction":
        return _estimate_fourier(state, fd_order=order, periodic=periodic)
    if name == "burgers_equation":
        return _estimate_burgers(state, fd_order=order, periodic=periodic)
    if name == "momentum_navier_stokes":
        return _estimate_ns_mu(
            state,
            constants,
            fd_order=order,
            periodic=periodic,
            include_advection=True,
        )
    if name == "stokes_flow":
        return _estimate_ns_mu(
            state,
            constants,
            fd_order=order,
            periodic=periodic,
            include_advection=False,
        )
    if name in ("fick_diffusion", "wave_equation", "advection_diffusion"):
        # Quotient-style Path A fallback when derivatives are supplied.
        return _estimate_quotient_path_a(state, constants, law_name=name, fd_order=order)
    return None


def _estimate_quotient_path_a(
    state: Mapping[str, Any],
    constants: Mapping[str, Any],
    *,
    law_name: str,
    fd_order: int,
) -> Optional[ImpliedErrorEstimate]:
    """Minimal Path-A estimates for remaining quotient makers (derivatives supplied)."""
    from moju.monitor.law_implied_diagnostics import (
        implied_D_fick_diffusion,
        implied_kappa_advection_diffusion,
        implied_wave_speed,
    )

    makers = {
        "fick_diffusion": implied_D_fick_diffusion,
        "wave_equation": implied_wave_speed,
        "advection_diffusion": implied_kappa_advection_diffusion,
    }
    maker = makers.get(law_name)
    if maker is None:
        return None
    # Build a trivial state_map identity for common keys.
    keys = {
        "fick_diffusion": {"phi_t": "phi_t", "phi_laplacian": "phi_laplacian"},
        "wave_equation": {"phi_tt": "phi_tt", "phi_laplacian": "phi_laplacian"},
        "advection_diffusion": {
            "phi_t": "phi_t",
            "u": "u",
            "phi_grad": "phi_grad",
            "phi_laplacian": "phi_laplacian",
        },
    }[law_name]
    fn = maker(keys)
    val = fn(dict(state), dict(constants))
    if val is None:
        return None
    v = jnp.asarray(val)
    y = _path_a_channel_error(v)
    rel = jnp.full(v.shape, RELIABILITY_CLEAN, dtype=jnp.int8)
    y_s, trunc = apply_reliability_safety(y, rel)
    return ImpliedErrorEstimate(
        value=v,
        error_half_width=y_s,
        truncation_reliable=trunc,
        reliability=rel,
        error_provenance={
            "truncation_probe": TRUNCATION_PROBE_NONE,
            "fd_order": int(fd_order),
            "dtype_eps": dtype_machine_eps(v.dtype),
            "formula": "path_a_float_noise",
            **reliability_provenance(),
        },
    )


def attach_implied_error_meta(
    meta: Dict[str, Any],
    estimate: ImpliedErrorEstimate,
) -> Dict[str, Any]:
    """Merge estimate fields into ``ImpliedPropertyResult.meta`` / closure debug."""
    out = dict(meta)
    out["error_half_width"] = estimate.error_half_width
    out["truncation_reliable"] = estimate.truncation_reliable
    if estimate.reliability is not None:
        out["reliability"] = estimate.reliability
    out["error_provenance"] = dict(estimate.error_provenance)
    return out


def enrich_implied_debug_with_error_estimates(
    debug: Dict[str, Any],
    *,
    state: Mapping[str, Any],
    constants: Mapping[str, Any],
    law_name: Optional[str],
    fd_order: int = DEFAULT_FD_ORDER,
    periodic: bool = False,
) -> Dict[str, Any]:
    """
    Attach ``error_half_width`` / ``reliability`` / ``truncation_reliable`` / ``error_provenance`` to a
    closure debug dict when a law name is known.
    """
    if not law_name:
        return debug
    est = estimate_implied_error(
        state,
        constants,
        law_name=str(law_name),
        fd_order=fd_order,
        periodic=periodic,
    )
    if est is None:
        return debug
    out = dict(debug)
    out["error_half_width"] = est.error_half_width
    out["truncation_reliable"] = est.truncation_reliable
    if est.reliability is not None:
        out["reliability"] = est.reliability
    out["error_provenance"] = dict(est.error_provenance)
    return out
