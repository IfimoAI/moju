"""
Law-linked implied constitutive audits.

Constitutive audits are the pointwise inference of a **governing parameter** (scalar
cases) or a **closure term** (vector / tensor cases), compared with the declared value
or model. For laminar laws (Navier–Stokes, Stokes, Burgers, and other non-turbulent
laws), the inferred quantity is the governing coefficient, not an eddy viscosity. For
turbulence-closure rows (k–ω, k–ε, Smagorinsky, compressible and incompressible), the
audit compares the closure's viscous term with what the field implies. Public API names
(``implied_*``, :class:`ImpliedPropertyResult`, …) are unchanged.

For selected :class:`Laws.*` entries, Moju can auto-append ``constitutive_audit`` rows whose
``implied_fn`` recovers a constitutive quantity from the governing-law fields.  The residual
fed to ``R_eff`` is the model-normalised fractional form

    delta = (Models.F(pred) - implied) / (|Models.F(pred)| + eps)

(see :func:`moju.monitor.closure_registry.compute_implied_delta_with_debug`).  This is the
same array shown in the constitutive divergence and consistency plots, so what is plotted
is what is scored.

``implied_fn`` comes in two flavours:

1. **Scalar-coefficient via safe division.**  The law rearranges to solve for a single
   material property (e.g. Fourier: ``alpha = T_t / T_laplacian``).  The helper uses
   :func:`_safe_ratio` to NaN-mask ill-conditioned regions and returns a scalar field
   shaped like the source fields.  Covers Fourier → α, Fick → D, wave → c,
   adv-diff → κ.

2. **Approximate / direct-field reconstruction.**  The law's constitutive term is vector
   or tensor valued and cannot be inverted to a scalar coefficient by safe division.  The
   helper returns the law-implied vector/tensor field directly (e.g.
   ``viscous_acceleration = u_t + (u·grad) u + grad p`` from the momentum balance) so the
   engine can compute element-wise ``Models.F(pred) - implied``.  μ rows (NS / Stokes) and
   Burgers **ν** use :func:`_project_scalar_coefficient` (LSQ projection onto ``u_laplacian``)
   to recover a per-point scalar viscosity from the momentum balance. Catalog μ / ν and any
   reported Reynolds number use **declared** reference velocity ``U`` and length ``L`` —
   never local ``|u|``. Ill-conditioned points (viscous term below
   :data:`DEFAULT_IMPLIED_TERM_FRACTION` of the largest balance term) are NaN-masked; when
   too few points remain the row is reported as **not identifiable**.

Both flavours feed into the same fractional residual via
:func:`moju.monitor.closure_registry.compute_implied_delta_with_debug`, producing an array
of the same shape as ``pred`` that flows uniformly into ``_r_eff_scalar``.

We avoid pairing **both** a group and a constitutive closure that are algebraically
equivalent given fixed scales (e.g. Fourier: only ``thermal_diffusivity``, not a separate
``fo`` implied row).

See README "Law-linked implied audits" and :func:`merge_law_implied_audit_specs`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp

from moju.piratio.laws import Laws

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _val(
    state: Dict[str, Any],
    constants: Dict[str, Any],
    law_sm: Dict[str, str],
    arg: str,
) -> Any:
    key = law_sm.get(arg)
    if key is None:
        return None
    v = state.get(key)
    if v is None:
        v = constants.get(key)
    return v


def _state_or_const(state: Dict[str, Any], constants: Dict[str, Any], key: str) -> Any:
    v = state.get(key)
    if v is None:
        v = constants.get(key)
    return v


# Conditioning gate for implied material properties (configurable via constants).
DEFAULT_IMPLIED_TERM_FRACTION: float = 0.1
DEFAULT_MIN_IDENTIFIABLE_FRACTION: float = 0.05
DEFAULT_MIN_IDENTIFIABLE_COUNT: int = 8
# Opt-in weakly-viscous guard (2.9.1): None / omit = off (legacy bit-identical).
DEFAULT_IMPLIED_MIN_TERM_RATIO_EPS: float = 1e-3
_NOT_IDENTIFIABLE_REASON_MIN_TERM = (
    "Constitutive viscosity check could not be evaluated: the constitutive basis "
    "is too weak relative to the dominant balance (implied_min_term_ratio). "
    "This does not mean the check passed."
)


@dataclass
class ImpliedPropertyResult:
    """
    Optional return type from ``implied_fn`` carrying a value plus conditioning metadata.

    The ``value`` is typically a governing parameter or closure term inferred pointwise
    from the field for comparison with the declared catalog value or model (laminar:
    governing coefficient; turbulence-closure rows: closure viscous term).

    :func:`moju.monitor.closure_registry.compute_implied_delta_with_debug` unwraps this into
    the residual array and merges ``meta`` into ``closure_debug``.
    """

    value: Any
    meta: Dict[str, Any] = field(default_factory=dict)


def _vec_norm_last(x: Any) -> jnp.ndarray:
    a = jnp.asarray(x)
    if a.ndim == 0:
        return jnp.abs(a)
    return jnp.sqrt(jnp.sum(a**2, axis=-1) + 1e-30)


def _inputs_finite_at_points(arr: Any, point_ndim: int) -> jnp.ndarray:
    """True where every component of ``arr`` is finite at each leading point index."""
    a = jnp.asarray(arr)
    fin = jnp.isfinite(a)
    if a.ndim > point_ndim:
        fin = fin.all(axis=tuple(range(point_ndim, a.ndim)))
    return fin


def _re_from_viscosity(
    U: Any,
    L: Any,
    nu_or_mu: Any,
    *,
    rho: Any = None,
    eps: float = 1e-30,
) -> jnp.ndarray:
    """
    Reynolds number from a viscosity estimate and declared reference scales.

    With ``rho`` provided: ``Re = rho U L / mu``. Otherwise ``Re = U L / nu``.
    Never uses local ``|u|``.
    """
    UL = jnp.asarray(U) * jnp.asarray(L)
    den = jnp.asarray(nu_or_mu) + eps
    if rho is not None:
        return (jnp.asarray(rho) * UL) / den
    return UL / den


def _gate_params(constants: Dict[str, Any]) -> Tuple[float, float, float, int]:
    """
    Return ``(term_fraction_threshold, fit_quality_threshold, min_frac, min_count)``.

    ``implied_fit_quality_fraction`` defaults to the same value as
    ``implied_term_fraction`` when unset.
    """
    thr = float(constants.get("implied_term_fraction", DEFAULT_IMPLIED_TERM_FRACTION))
    fit_thr = float(constants.get("implied_fit_quality_fraction", thr))
    min_frac = float(
        constants.get("implied_min_identifiable_fraction", DEFAULT_MIN_IDENTIFIABLE_FRACTION)
    )
    min_count = int(
        constants.get("implied_min_identifiable_count", DEFAULT_MIN_IDENTIFIABLE_COUNT)
    )
    return thr, fit_thr, min_frac, min_count


def _optional_min_term_ratio(constants: Dict[str, Any]) -> Optional[float]:
    """``None`` when the weakly-viscous guard is off (default)."""
    raw = constants.get("implied_min_term_ratio", None)
    if raw is None:
        return None
    return float(raw)


def _min_term_ratio_eps(constants: Dict[str, Any]) -> float:
    return float(
        constants.get("implied_min_term_ratio_eps", DEFAULT_IMPLIED_MIN_TERM_RATIO_EPS)
    )


def _host_float_or_traced(x: Any) -> Any:
    """Match pre-cf72b63 ``float(...)`` when concrete scalar; keep arrays/tracers."""
    try:
        return float(x)
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        return x


def _as_declared_coeff(x: Any) -> Any:
    """Scalar → ``()``; pointwise declared fields keep their shape."""
    a = jnp.asarray(x)
    if a.size == 1:
        return a.reshape(())
    return a


def _resolve_declared_nu_star(
    state: Dict[str, Any],
    constants: Dict[str, Any],
    law_sm: Dict[str, str],
    *,
    rho: Any = None,
    U: Any = None,
    L: Any = None,
) -> Any:
    """
    Declared viscosity coefficient matching the LSQ basis units.

    Precedence (unchanged from pre-cf72b63 semantics):

    1. kinematic ``nu`` if present;
    2. ``mu / (rho U L)`` when all four are present **and** ``ρUL ≠ 0``;
    3. ``1/re`` when ``re`` is present **and** ``re ≠ 0``;
    4. ``1.0``.

    When ``μ,ρ,U,L`` are present but ``ρUL = 0``, fall through to (3)/(4)
    (do not short-circuit to 1.0). Presence checks use Python ``None``; magnitude
    checks use nested ``jnp.where`` (tracer-safe under batched ``evaluate``).

    Scalar concrete returns are Python ``float`` (IEEE binary64) — same as the
    former host ``float(...)`` conversion. Pointwise declared fields (e.g. ``nu``
    shaped ``(N,)``) stay arrays. Under tracers / jit with default
    ``jax_enable_x64=False``, array dtype is float32.
    """
    one = jnp.asarray(1.0)

    nu = _val(state, constants, law_sm, "nu")
    if nu is None:
        nu = _state_or_const(state, constants, "nu")
    if nu is not None:
        return _host_float_or_traced(_as_declared_coeff(nu))

    mu = _val(state, constants, law_sm, "mu")
    if mu is None:
        mu = _state_or_const(state, constants, "mu")
    if rho is None:
        rho = _val(state, constants, law_sm, "rho")
    if rho is None:
        rho = _state_or_const(state, constants, "rho")
    if U is None or L is None:
        U2, L2 = _resolve_ref_UL(state, constants, law_sm)
        if U is None:
            U = U2
        if L is None:
            L = L2

    re = _val(state, constants, law_sm, "re")
    if re is None:
        re = _state_or_const(state, constants, "re")
    # 1/Re if Re present and nonzero, else 1.0 (shared fall-through).
    if re is not None:
        re_a = _as_declared_coeff(re)
        from_re = jnp.where(jnp.abs(re_a) > 0.0, one / re_a, one)
    else:
        from_re = one

    if mu is not None and rho is not None and U is not None and L is not None:
        den = _as_declared_coeff(
            jnp.asarray(rho) * jnp.asarray(U) * jnp.asarray(L)
        )
        mu_a = _as_declared_coeff(mu)
        # Nested where: μ/(ρUL) when den≠0, else Re fall-through (or 1.0).
        return _host_float_or_traced(jnp.where(jnp.abs(den) > 0.0, mu_a / den, from_re))

    return _host_float_or_traced(from_re)


def _resolve_ref_UL(
    state: Dict[str, Any],
    constants: Dict[str, Any],
    law_sm: Dict[str, str],
) -> Tuple[Optional[Any], Optional[Any]]:
    """Declared reference velocity ``U`` and length ``L`` (law map, then state/constants)."""
    U = _val(state, constants, law_sm, "U")
    if U is None:
        U = _state_or_const(state, constants, "U")
    L = _val(state, constants, law_sm, "L")
    if L is None:
        L = _state_or_const(state, constants, "L")
    return U, L


def _optional_body_force(
    state: Dict[str, Any],
    constants: Dict[str, Any],
    law_sm: Dict[str, str],
) -> Optional[jnp.ndarray]:
    f = _val(state, constants, law_sm, "f")
    if f is None:
        f = _state_or_const(state, constants, "f")
    if f is None:
        f = _state_or_const(state, constants, "body_force")
    return None if f is None else jnp.asarray(f)


def _global_scalar_coefficient(rhs: Any, basis: Any, mask: Any) -> jnp.ndarray:
    """Domain LSQ coefficient ``coef`` for ``rhs ~= coef * basis`` on ``mask``."""
    rhs_a = jnp.asarray(rhs)
    basis_a = jnp.asarray(basis)
    m = jnp.asarray(mask)
    if m.ndim == rhs_a.ndim - 1:
        w = m[..., None]
    else:
        w = m
    w = jnp.where(w, 1.0, 0.0)
    numerator = jnp.sum(w * rhs_a * basis_a)
    denominator = jnp.sum(w * basis_a * basis_a)
    return _safe_ratio(numerator, denominator)


_NOT_IDENTIFIABLE_REASON = (
    "Constitutive viscosity check could not be evaluated: too few points satisfy "
    "the term-fraction and fit-quality gates. This does not mean the check passed."
)


def _apply_viscosity_conditioning(
    beta: Any,
    rhs: Any,
    basis: Any,
    balance_terms: Sequence[Any],
    *,
    term_threshold: float,
    fit_threshold: float,
    min_frac: float,
    min_count: int,
    min_term_ratio: Optional[float] = None,
    min_term_ratio_eps: float = DEFAULT_IMPLIED_MIN_TERM_RATIO_EPS,
    nu_star: Any = 1.0,
    error_aware: bool = False,
    basis_half_width: Any = None,
    balance_half_widths: Optional[Sequence[Any]] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
    """
    Gate a pointwise viscosity coefficient for implied-property scoring.

    Both checks are required (defaults 0.1 via ``implied_term_fraction`` /
    ``implied_fit_quality_fraction``):

    1. **Term fraction** — ``|β ∇²u| / max_i |term_i|`` ≥ ``term_threshold``.
    2. **Fit quality** — ``|β ∇²u| / (|β ∇²u| + |rhs − β ∇²u|)`` ≥ ``fit_threshold``.

    Opt-in weakly-viscous guard (``min_term_ratio`` set, e.g. 0.05):

        r(x) = |B| ν_★ / max(max_{i≠ν}|T_i|, ε_T),  ε_T = τ_ε RMS(max|T_i|)

    Points with ``r < min_term_ratio`` are not identifiable. When ``error_aware``
    (``implied_error_estimates`` on with the guard), magnitudes are floored by
    derivative half-widths ``Y`` when provided, else by a dtype roundoff floor.

    Returns ``(beta_masked, beta_global, meta)``.
    """
    b = jnp.asarray(beta)
    ba = jnp.asarray(basis)
    rhs_a = jnp.asarray(rhs)
    if b.ndim == ba.ndim - 1:
        visc = b[..., None] * ba
    else:
        visc = b * ba
    pt = _vec_norm_last(visc)
    fit_res = _vec_norm_last(rhs_a - visc)
    fit_quality = pt / (pt + fit_res + 1e-30)

    tmax = pt
    for term in balance_terms:
        if term is None:
            continue
        tmax = jnp.maximum(tmax, _vec_norm_last(term))
    term_fraction = jnp.where(tmax > 0, pt / tmax, jnp.zeros_like(pt))

    # Classify by inputs first, then by the conditioning test (2.4.2):
    # - non-finite: any required input (rhs / basis / balance terms) is non-finite
    # - not identifiable: inputs finite, but conditioning fails *or* is undefined
    #   (e.g. 0/0 → non-finite β / fit_quality from perfectly finite inputs)
    # - selected: inputs finite and conditioning defined and passes thresholds
    # β itself is *derived* and must not drive the non-finite bucket.
    point_ndim = int(b.ndim)
    inputs_finite = _inputs_finite_at_points(rhs_a, point_ndim) & _inputs_finite_at_points(
        ba, point_ndim
    )
    for term in balance_terms:
        if term is None:
            continue
        inputs_finite = inputs_finite & _inputs_finite_at_points(term, point_ndim)
    conditioning_defined = (
        jnp.isfinite(fit_quality)
        & jnp.isfinite(term_fraction)
        & jnp.isfinite(b)
    )
    passes_thresholds = (fit_quality >= float(fit_threshold)) & (
        term_fraction >= float(term_threshold)
    )

    # Opt-in basis-strength guard. When off, skip all new tensors so the legacy
    # path stays bit-identical.
    basis_ratio = None
    if min_term_ratio is not None:
        other_max = None
        for term in balance_terms:
            if term is None:
                continue
            tn = _vec_norm_last(term)
            other_max = tn if other_max is None else jnp.maximum(other_max, tn)
        if other_max is None:
            other_max = jnp.zeros(b.shape[:point_ndim], dtype=ba.dtype)
        basis_mag = _vec_norm_last(ba)
        if error_aware:
            eps = jnp.finfo(ba.dtype).eps
            if basis_half_width is not None:
                yb = jnp.asarray(basis_half_width)
                yb_n = _vec_norm_last(yb) if yb.ndim == ba.ndim else yb
                basis_mag = jnp.maximum(basis_mag, yb_n)
            else:
                basis_mag = jnp.maximum(basis_mag, eps * (1.0 + basis_mag))
            if balance_half_widths is not None:
                y_max = None
                for yw in balance_half_widths:
                    if yw is None:
                        continue
                    yn = _vec_norm_last(yw)
                    y_max = yn if y_max is None else jnp.maximum(y_max, yn)
                if y_max is not None:
                    other_max = jnp.maximum(other_max, y_max)
            else:
                other_max = jnp.maximum(other_max, eps * (1.0 + other_max))
        eps_T = jnp.asarray(float(min_term_ratio_eps), dtype=ba.dtype) * jnp.sqrt(
            jnp.mean(other_max.astype(ba.dtype) ** 2)
        )
        denom = jnp.maximum(other_max, eps_T)
        basis_ratio = (basis_mag * jnp.asarray(nu_star, dtype=ba.dtype)) / denom
        guard_ok = jnp.isfinite(basis_ratio) & (basis_ratio >= float(min_term_ratio))
        mask = inputs_finite & conditioning_defined & passes_thresholds & guard_ok
        not_identifiable_mask = inputs_finite & ~(
            conditioning_defined & passes_thresholds & guard_ok
        )
    else:
        # Scoring gate (same points used for β wipe / n_identifiable).
        mask = inputs_finite & conditioning_defined & passes_thresholds
        # Coverage NI exclusions (same function; not a parallel reimplementation).
        not_identifiable_mask = inputs_finite & ~(conditioning_defined & passes_thresholds)
    # Keep counts / flags as JAX arrays so this path is jit/vmap-safe. Host code
    # converts with bool()/int() when building reports outside a transform.
    n_tot = int(mask.size)  # static shape → concrete Python int
    n_ok = jnp.sum(mask.astype(jnp.int32))
    excluded_fraction = 1.0 - (n_ok.astype(jnp.float32) / float(max(n_tot, 1)))
    # Absolute floor scales down on tiny evaluation sets (unit tests / single points).
    eff_min_count = min(int(min_count), max(1, n_tot))
    identifiable = (n_ok >= int(eff_min_count)) & (
        n_ok.astype(jnp.float32) / float(max(n_tot, 1)) >= float(min_frac)
    )
    beta_masked = jnp.where(mask, b, jnp.nan)
    beta_global = _global_scalar_coefficient(rhs_a, ba, mask)
    meta: Dict[str, Any] = {
        "term_fraction": term_fraction,
        "fit_quality": fit_quality,
        "conditioning_threshold": float(term_threshold),
        "fit_quality_threshold": float(fit_threshold),
        "excluded_fraction": excluded_fraction,
        "n_identifiable": n_ok,
        "n_total": n_tot,
        "identifiable": identifiable,
        # Scoring-identifiable points (finite inputs ∧ defined conditioning ∧ thresholds).
        "identifiable_mask": mask,
        # Finite inputs where conditioning fails or is undefined — n_not_identifiable.
        "not_identifiable_mask": not_identifiable_mask,
        # Status string is derived on the host from ``identifiable`` (see
        # ``materialize_identifiability_meta``); do not branch on tracers here.
        "min_identifiable_fraction": float(min_frac),
        "min_identifiable_count": int(min_count),
        "nu_star_pointwise": beta_masked,
        "nu_star_global": beta_global,
        "reason": _NOT_IDENTIFIABLE_REASON,  # only meaningful when not identifiable
    }
    if min_term_ratio is not None:
        meta["implied_min_term_ratio"] = float(min_term_ratio)
        meta["implied_min_term_ratio_eps"] = float(min_term_ratio_eps)
        # Keep declared ν★ as array/scalar under batched evaluate (no host float()).
        meta["declared_nu_star"] = _as_declared_coeff(nu_star)
        meta["basis_term_ratio"] = basis_ratio
        meta["min_term_ratio_guard"] = True
        meta["min_term_ratio_error_aware"] = bool(error_aware)
        meta["min_term_ratio_reason"] = _NOT_IDENTIFIABLE_REASON_MIN_TERM
    return beta_masked, beta_global, meta


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    try:
        return bool(jnp.asarray(value).item())
    except (TypeError, ValueError, AttributeError):
        return bool(value)


def is_not_identifiable(meta: Optional[Mapping[str, Any]]) -> bool:
    """True when a closure_debug / identifiability meta marks the row not identifiable."""
    if not meta:
        return False
    if meta.get("status") == "not_identifiable":
        return True
    if "identifiable" in meta:
        return not _as_bool(meta.get("identifiable"), default=True)
    return False


def materialize_identifiability_meta(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert tracer-friendly identifiability fields to host Python scalars/strings."""
    out = dict(meta)
    ident_b = _as_bool(out.get("identifiable", True), default=True)
    out["identifiable"] = ident_b
    out["status"] = "ok" if ident_b else "not_identifiable"
    for key in ("n_identifiable", "n_total"):
        if key in out and out[key] is not None:
            try:
                out[key] = int(jnp.asarray(out[key]).item())
            except (TypeError, ValueError):
                out[key] = int(out[key])
    if "excluded_fraction" in out and out["excluded_fraction"] is not None:
        try:
            out["excluded_fraction"] = float(jnp.asarray(out["excluded_fraction"]).item())
        except (TypeError, ValueError):
            out["excluded_fraction"] = float(out["excluded_fraction"])
    if ident_b:
        out.pop("reason", None)
    elif "reason" not in out:
        out["reason"] = _NOT_IDENTIFIABLE_REASON
    return out


# ---------------------------------------------------------------------------
# Direct implied constitutive terms
# ---------------------------------------------------------------------------


def _safe_ratio(
    numerator: Any,
    denominator: Any,
    *,
    rel_floor: float = 1e-9,
    abs_floor: float = 1e-30,
) -> jnp.ndarray:
    """Return ``numerator / denominator`` and mark ill-conditioned divisions as NaN."""
    num = jnp.asarray(numerator)
    den = jnp.asarray(denominator)
    abs_den = jnp.abs(den)
    finite_abs_den = jnp.where(jnp.isfinite(abs_den), abs_den, 0.0)
    scale = jnp.max(finite_abs_den)
    floor = jnp.maximum(jnp.asarray(abs_floor, dtype=abs_den.dtype), jnp.asarray(rel_floor, dtype=abs_den.dtype) * scale)
    invalid = (~jnp.isfinite(num)) | (~jnp.isfinite(den)) | (abs_den <= floor)
    return jnp.where(invalid, jnp.nan, num / den)


def _project_scalar_coefficient(rhs: Any, basis: Any) -> jnp.ndarray:
    """Least-squares coefficient ``coef`` for ``rhs ~= coef * basis`` over the last axis."""
    rhs_a = jnp.asarray(rhs)
    basis_a = jnp.asarray(basis)
    if rhs_a.shape[-1] != basis_a.shape[-1]:
        raise ValueError("projection rhs and basis must share the same last-axis dimension")
    numerator = jnp.sum(rhs_a * basis_a, axis=-1)
    denominator = jnp.sum(basis_a * basis_a, axis=-1)
    return _safe_ratio(numerator, denominator)


def implied_alpha_fourier_conduction(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """Recover ``alpha`` from ``T_t = alpha * T_laplacian``."""

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        T_t = _val(state, constants, law_sm, "T_t")
        T_lap = _val(state, constants, law_sm, "T_laplacian")
        if T_t is None or T_lap is None:
            return None
        return _safe_ratio(T_t, T_lap)

    return implied_fn


def implied_D_fick_diffusion(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """Recover mass diffusivity ``D`` from ``phi_t = D * phi_laplacian``."""

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        pt = _val(state, constants, law_sm, "phi_t")
        pl = _val(state, constants, law_sm, "phi_laplacian")
        if pt is None or pl is None:
            return None
        return _safe_ratio(pt, pl)

    return implied_fn


def implied_wave_speed(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """Recover wave speed ``c`` from ``phi_tt = c**2 * phi_laplacian``."""

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        ptt = _val(state, constants, law_sm, "phi_tt")
        pl = _val(state, constants, law_sm, "phi_laplacian")
        if ptt is None or pl is None:
            return None
        c2 = _safe_ratio(ptt, pl)
        return jnp.where(jnp.isfinite(c2) & (c2 >= 0.0), jnp.sqrt(c2), jnp.nan)

    return implied_fn


def implied_kappa_advection_diffusion(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """Recover ``kappa`` from advection-diffusion fields."""

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        phi_t = _val(state, constants, law_sm, "phi_t")
        u = _val(state, constants, law_sm, "u")
        g = _val(state, constants, law_sm, "phi_grad")
        lap = _val(state, constants, law_sm, "phi_laplacian")
        L = _state_or_const(state, constants, "L")
        if phi_t is None or u is None or g is None or lap is None or L is None:
            return None
        u_a = jnp.asarray(u)
        g_a = jnp.asarray(g)
        if u_a.shape[-1] != g_a.shape[-1]:
            return None
        rhs = jnp.asarray(phi_t) + jnp.sum(g_a * u_a, axis=-1)
        numerator = rhs * _vec_norm_last(u_a) * jnp.asarray(L)
        return _safe_ratio(numerator, lap)

    return implied_fn


def implied_mu_momentum_navier_stokes(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """
    Recover dynamic viscosity from the nondimensional momentum balance by LSQ.

    Solves pointwise (and globally on the identifiable set)

        ν̃* = argmin || (u_t + (u·∇)u + ∇p − f) − ν* ∇²u ||

    then ``μ̃ = ρ U L ν̃*`` with **declared** reference ``U``, ``L`` (never local ``|u|``).
    """

    def implied_fn(
        state: Dict[str, Any], constants: Dict[str, Any]
    ) -> Optional[ImpliedPropertyResult]:
        u_t = _val(state, constants, law_sm, "u_t")
        u = _val(state, constants, law_sm, "u")
        u_grad = _val(state, constants, law_sm, "u_grad")
        p_grad = _val(state, constants, law_sm, "p_grad")
        u_lap = _val(state, constants, law_sm, "u_laplacian")
        rho = _val(state, constants, law_sm, "rho")
        if rho is None:
            rho = _state_or_const(state, constants, "rho")
        U, L = _resolve_ref_UL(state, constants, law_sm)
        if any(v is None for v in (u_t, u, u_grad, p_grad, u_lap, rho, U, L)):
            return None
        u_a = jnp.asarray(u)
        adv = jnp.einsum("...ij,...j->...i", jnp.asarray(u_grad), u_a)
        f = _optional_body_force(state, constants, law_sm)
        rhs = jnp.asarray(u_t) + adv + jnp.asarray(p_grad)
        if f is not None:
            rhs = rhs - f
        u_lap_a = jnp.asarray(u_lap)
        beta = _project_scalar_coefficient(rhs, u_lap_a)
        thr, fit_thr, min_frac, min_count = _gate_params(constants)
        balance = [jnp.asarray(u_t), adv, jnp.asarray(p_grad)]
        if f is not None:
            balance.append(f)
        mtr = _optional_min_term_ratio(constants)
        nu_star = _resolve_declared_nu_star(
            state, constants, law_sm, rho=rho, U=U, L=L
        )
        beta_m, beta_g, meta = _apply_viscosity_conditioning(
            beta,
            rhs,
            u_lap_a,
            balance,
            term_threshold=thr,
            fit_threshold=fit_thr,
            min_frac=min_frac,
            min_count=min_count,
            min_term_ratio=mtr,
            min_term_ratio_eps=_min_term_ratio_eps(constants),
            nu_star=nu_star,
            error_aware=bool(constants.get("implied_error_estimates", False))
            and mtr is not None,
        )
        scale = jnp.asarray(rho) * jnp.asarray(U) * jnp.asarray(L)
        mu_pw = beta_m * scale
        mu_g = beta_g * scale
        mu_pw = jnp.where(meta["identifiable"], mu_pw, jnp.full_like(mu_pw, jnp.nan))
        meta.update(
            {
                "mu_tilde_pointwise": mu_pw,
                "mu_tilde_global": mu_g,
                "re_tilde_global": _re_from_viscosity(U, L, mu_g, rho=rho),
                "re_tilde_pointwise": _re_from_viscosity(U, L, mu_pw, rho=rho),
                "reference_U": jnp.asarray(U),
                "reference_L": jnp.asarray(L),
                # Opt-in noise normalization (Moju 2.2): ε_μ from catalog-β balance.
                "noise_rhs": rhs,
                "noise_basis": u_lap_a,
                "noise_scale": scale,
            }
        )
        return ImpliedPropertyResult(value=mu_pw, meta=meta)

    return implied_fn


def implied_mu_stokes_flow(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """
    Recover dynamic viscosity from Stokes balance by LSQ onto ``u_laplacian``.

    ``ν̃* = argmin || ∇p − ν* ∇²u ||``, then ``μ̃ = ρ U L ν̃*`` with declared ``U``, ``L``.
    """

    def implied_fn(
        state: Dict[str, Any], constants: Dict[str, Any]
    ) -> Optional[ImpliedPropertyResult]:
        p_grad = _val(state, constants, law_sm, "p_grad")
        u_lap = _val(state, constants, law_sm, "u_laplacian")
        rho = _val(state, constants, law_sm, "rho")
        if rho is None:
            rho = _state_or_const(state, constants, "rho")
        U, L = _resolve_ref_UL(state, constants, law_sm)
        if any(v is None for v in (p_grad, u_lap, rho, U, L)):
            return None
        rhs = jnp.asarray(p_grad)
        u_lap_a = jnp.asarray(u_lap)
        beta = _project_scalar_coefficient(rhs, u_lap_a)
        thr, fit_thr, min_frac, min_count = _gate_params(constants)
        mtr = _optional_min_term_ratio(constants)
        nu_star = _resolve_declared_nu_star(
            state, constants, law_sm, rho=rho, U=U, L=L
        )
        beta_m, beta_g, meta = _apply_viscosity_conditioning(
            beta,
            rhs,
            u_lap_a,
            [rhs],
            term_threshold=thr,
            fit_threshold=fit_thr,
            min_frac=min_frac,
            min_count=min_count,
            min_term_ratio=mtr,
            min_term_ratio_eps=_min_term_ratio_eps(constants),
            nu_star=nu_star,
            error_aware=bool(constants.get("implied_error_estimates", False))
            and mtr is not None,
        )
        scale = jnp.asarray(rho) * jnp.asarray(U) * jnp.asarray(L)
        mu_pw = beta_m * scale
        mu_g = beta_g * scale
        mu_pw = jnp.where(meta["identifiable"], mu_pw, jnp.full_like(mu_pw, jnp.nan))
        meta.update(
            {
                "mu_tilde_pointwise": mu_pw,
                "mu_tilde_global": mu_g,
                "re_tilde_global": _re_from_viscosity(U, L, mu_g, rho=rho),
                "re_tilde_pointwise": _re_from_viscosity(U, L, mu_pw, rho=rho),
                "reference_U": jnp.asarray(U),
                "reference_L": jnp.asarray(L),
                "noise_rhs": rhs,
                "noise_basis": u_lap_a,
                "noise_scale": scale,
            }
        )
        return ImpliedPropertyResult(value=mu_pw, meta=meta)

    return implied_fn


def implied_nu_burgers_equation(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """
    Recover kinematic viscosity ν by LSQ of Burgers inertial terms onto ``u_laplacian``.

    Returns ν̃ directly (catalog ``ν = U L / Re``). Declared ``U``, ``L`` are used only when
    reporting ``Rẽ = U L / ν̃``. Conditioning gate matches NS/Stokes.
    """

    def implied_fn(
        state: Dict[str, Any], constants: Dict[str, Any]
    ) -> Optional[ImpliedPropertyResult]:
        u_t = _val(state, constants, law_sm, "u_t")
        u = _val(state, constants, law_sm, "u")
        u_grad = _val(state, constants, law_sm, "u_grad")
        u_lap = _val(state, constants, law_sm, "u_laplacian")
        if any(v is None for v in (u_t, u, u_grad, u_lap)):
            return None
        u_a = jnp.asarray(u)
        adv = jnp.einsum("...ij,...j->...i", jnp.asarray(u_grad), u_a)
        rhs = jnp.asarray(u_t) + adv
        u_lap_a = jnp.asarray(u_lap)
        beta = _project_scalar_coefficient(rhs, u_lap_a)
        thr, fit_thr, min_frac, min_count = _gate_params(constants)
        mtr = _optional_min_term_ratio(constants)
        nu_star = _resolve_declared_nu_star(state, constants, law_sm)
        beta_m, beta_g, meta = _apply_viscosity_conditioning(
            beta,
            rhs,
            u_lap_a,
            [jnp.asarray(u_t), adv],
            term_threshold=thr,
            fit_threshold=fit_thr,
            min_frac=min_frac,
            min_count=min_count,
            min_term_ratio=mtr,
            min_term_ratio_eps=_min_term_ratio_eps(constants),
            nu_star=nu_star,
            error_aware=bool(constants.get("implied_error_estimates", False))
            and mtr is not None,
        )
        beta_m = jnp.where(meta["identifiable"], beta_m, jnp.full_like(beta_m, jnp.nan))
        U, L = _resolve_ref_UL(state, constants, law_sm)
        meta.update(
            {
                "nu_tilde_pointwise": beta_m,
                "nu_tilde_global": beta_g,
                "noise_rhs": rhs,
                "noise_basis": u_lap_a,
            }
        )
        if U is not None and L is not None:
            meta["re_tilde_global"] = _re_from_viscosity(U, L, beta_g)
            meta["re_tilde_pointwise"] = _re_from_viscosity(U, L, beta_m)
            meta["reference_U"] = jnp.asarray(U)
            meta["reference_L"] = jnp.asarray(L)
        return ImpliedPropertyResult(value=beta_m, meta=meta)

    return implied_fn


def implied_stress_hookes(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """
    Subtract-mode implied for :func:`Laws.hookes_law_residual`.

    Returns the PINN-predicted stress vector so the engine can compute
    ``raw = Models.isotropic_linear_stress(E, nu, strain) − stress_pinn``.
    """

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        stress = _val(state, constants, law_sm, "stress")
        if stress is None:
            return None
        return jnp.asarray(stress)

    return implied_fn


def implied_rho_mass_compressible(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """
    Subtract-mode implied for :func:`Laws.mass_compressible`.

    Returns the PINN-predicted density so the engine can compute
    ``raw = Models.ideal_gas_rho(P, R, T) − rho_pinn``
    (or the Boussinesq variant).
    """

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        rho = _val(state, constants, law_sm, "rho")
        if rho is None:
            return None
        return jnp.asarray(rho)

    return implied_fn


def implied_viscous_acceleration_incompressible(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """Implied Newtonian viscous acceleration u_t + (u·∇)u + ∇p from the momentum balance."""

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        u_t = _val(state, constants, law_sm, "u_t")
        u = _val(state, constants, law_sm, "u")
        u_grad = _val(state, constants, law_sm, "u_grad")
        p_grad = _val(state, constants, law_sm, "p_grad")
        if u_t is None or u is None or u_grad is None or p_grad is None:
            return None
        adv = jnp.einsum("...ij,...j->...i", jnp.asarray(u_grad), jnp.asarray(u))
        return jnp.asarray(u_t) + adv + jnp.asarray(p_grad)

    return implied_fn


def implied_viscous_acceleration_compressible(law_sm: Dict[str, str]) -> Callable[..., Any]:
    """Implied ρ(u_t + u·∇u) + ∇p for the simplified compressible momentum form."""

    def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
        rho = _val(state, constants, law_sm, "rho")
        u_t = _val(state, constants, law_sm, "u_t")
        u = _val(state, constants, law_sm, "u")
        u_grad = _val(state, constants, law_sm, "u_grad")
        p_grad = _val(state, constants, law_sm, "p_grad")
        if rho is None or u_t is None or u is None or u_grad is None or p_grad is None:
            return None
        adv = jnp.einsum("...ij,...j->...i", jnp.asarray(u_grad), jnp.asarray(u))
        rho_b = jnp.asarray(rho)[..., jnp.newaxis]
        return rho_b * (jnp.asarray(u_t) + adv) + jnp.asarray(p_grad)

    return implied_fn


# ---------------------------------------------------------------------------
# Registry: law_name -> list of audit spec dict fragments (merged into engine lists)
# ---------------------------------------------------------------------------

# ``residual_basename`` becomes ``{basename}/implied_delta`` under constitutive/ or scaling/.
# ``include_ref_delta``: when False, skip F(pred)-F(ref) even if state_ref is set.

_LAW_IMPLIED_ROWS: Dict[str, List[Dict[str, Any]]] = {
    "fourier_conduction": [
        {
            "category": "constitutive",
            "name": "thermal_diffusivity",
            "output_key": "alpha",
            "state_map": {"k": "k", "rho": "rho", "cp": "cp"},
            "implied_maker": implied_alpha_fourier_conduction,
            "residual_basename": "thermal_diffusivity/law_fourier_conduction",
            "include_ref_delta": True,
        },
    ],
    "fick_diffusion": [
        {
            "category": "constitutive",
            "name": "mass_diffusivity",
            "output_key": "D",
            "state_map": {"fo_mass": "fo_mass", "t": "t", "L": "L"},
            "implied_maker": implied_D_fick_diffusion,
            "residual_basename": "mass_diffusivity/law_fick_diffusion",
            "include_ref_delta": True,
        },
    ],
    "wave_equation": [
        {
            "category": "constitutive",
            "name": "wave_speed_from_st",
            "output_key": "c",
            "state_map": {"omega": "omega", "L": "L", "st_wave": "st_wave"},
            "implied_maker": implied_wave_speed,
            "residual_basename": "wave_speed_from_st/law_wave_equation",
            "include_ref_delta": True,
        },
    ],
    "advection_diffusion": [
        {
            "category": "constitutive",
            "name": "scalar_diffusivity_from_pe",
            "output_key": "kappa",
            "state_map": {"u": "u", "L": "L", "pe": "pe"},
            "implied_maker": implied_kappa_advection_diffusion,
            "residual_basename": "scalar_diffusivity_from_pe/law_advection_diffusion",
            "include_ref_delta": True,
        },
    ],
    "momentum_navier_stokes": [
        {
            "category": "constitutive",
            "name": "dynamic_viscosity_from_re",
            "output_key": "mu",
            "state_map": {"rho": "rho", "U": "U", "L": "L", "re": "re"},
            "implied_maker": implied_mu_momentum_navier_stokes,
            "residual_basename": "dynamic_viscosity_from_re/law_momentum_navier_stokes",
            "include_ref_delta": True,
        },
    ],
    "stokes_flow": [
        {
            "category": "constitutive",
            "name": "dynamic_viscosity_from_re",
            "output_key": "mu",
            "state_map": {"rho": "rho", "U": "U", "L": "L", "re": "re"},
            "implied_maker": implied_mu_stokes_flow,
            "residual_basename": "dynamic_viscosity_from_re/law_stokes_flow",
            "include_ref_delta": True,
        },
    ],
    "burgers_equation": [
        {
            "category": "constitutive",
            "name": "kinematic_viscosity_from_re",
            "output_key": "nu",
            "state_map": {"U": "U", "L": "L", "re": "re"},
            "implied_maker": implied_nu_burgers_equation,
            "residual_basename": "kinematic_viscosity_from_re/law_burgers_equation",
            "include_ref_delta": True,
        },
    ],
    "momentum_incompressible_newtonian_laplacian": [
        {
            "category": "constitutive",
            "name": "turbulent_viscous_acceleration_k_omega",
            "output_key": "viscous_accel",
            "state_map": {
                "u_laplacian": "u_laplacian",
                "nu_molecular": "nu_molecular",
                "k": "k",
                "omega": "omega",
                "omega0": "omega0",
            },
            "implied_maker": implied_viscous_acceleration_incompressible,
            "residual_basename": "turbulent_viscous_acceleration_k_omega/law_momentum_incompressible_newtonian_laplacian",
            "include_ref_delta": True,
        },
        {
            "category": "constitutive",
            "name": "turbulent_viscous_acceleration_k_epsilon",
            "output_key": "viscous_accel",
            "state_map": {
                "u_laplacian": "u_laplacian",
                "nu_molecular": "nu_molecular",
                "C_mu": "C_mu",
                "k": "k",
                "epsilon": "epsilon",
                "eps0": "eps0",
            },
            "implied_maker": implied_viscous_acceleration_incompressible,
            "residual_basename": "turbulent_viscous_acceleration_k_epsilon/law_momentum_incompressible_newtonian_laplacian",
            "include_ref_delta": True,
        },
        {
            "category": "constitutive",
            "name": "turbulent_viscous_acceleration_smagorinsky",
            "output_key": "viscous_accel",
            "state_map": {
                "u_laplacian": "u_laplacian",
                "nu_molecular": "nu_molecular",
                "Cs": "Cs",
                "Delta": "Delta",
                "strain_rate_magnitude": "strain_rate_magnitude",
            },
            "implied_maker": implied_viscous_acceleration_incompressible,
            "residual_basename": "turbulent_viscous_acceleration_smagorinsky/law_momentum_incompressible_newtonian_laplacian",
            "include_ref_delta": True,
        },
    ],
    "hookes_law_residual": [
        {
            "category": "constitutive",
            "name": "isotropic_linear_stress",
            "output_key": "stress_model",
            "state_map": {"E": "E", "nu": "nu", "strain": "strain"},
            "implied_maker": implied_stress_hookes,
            "residual_basename": "isotropic_linear_stress/law_hookes_law_residual",
            "include_ref_delta": True,
        },
    ],
    "mass_compressible": [
        {
            "category": "constitutive",
            "name": "ideal_gas_rho",
            "output_key": "rho_model",
            "state_map": {"P": "P", "R": "R", "T": "T"},
            "implied_maker": implied_rho_mass_compressible,
            "residual_basename": "ideal_gas_rho/law_mass_compressible",
            "include_ref_delta": True,
        },
        {
            "category": "constitutive",
            "name": "boussinesq_rho",
            "output_key": "rho_model",
            "state_map": {"rho0": "rho0", "beta": "beta", "dT": "dT"},
            "implied_maker": implied_rho_mass_compressible,
            "residual_basename": "boussinesq_rho/law_mass_compressible",
            "include_ref_delta": True,
        },
    ],
    "momentum_compressible_newtonian_laplacian": [
        {
            "category": "constitutive",
            "name": "turbulent_viscous_acceleration_compressible_k_omega",
            "output_key": "viscous_accel",
            "state_map": {
                "rho": "rho",
                "u_laplacian": "u_laplacian",
                "nu_molecular": "nu_molecular",
                "k": "k",
                "omega": "omega",
                "omega0": "omega0",
            },
            "implied_maker": implied_viscous_acceleration_compressible,
            "residual_basename": "turbulent_viscous_acceleration_compressible_k_omega/law_momentum_compressible_newtonian_laplacian",
            "include_ref_delta": True,
        },
        {
            "category": "constitutive",
            "name": "turbulent_viscous_acceleration_compressible_k_epsilon",
            "output_key": "viscous_accel",
            "state_map": {
                "rho": "rho",
                "u_laplacian": "u_laplacian",
                "nu_molecular": "nu_molecular",
                "C_mu": "C_mu",
                "k": "k",
                "epsilon": "epsilon",
                "eps0": "eps0",
            },
            "implied_maker": implied_viscous_acceleration_compressible,
            "residual_basename": "turbulent_viscous_acceleration_compressible_k_epsilon/law_momentum_compressible_newtonian_laplacian",
            "include_ref_delta": True,
        },
        {
            "category": "constitutive",
            "name": "turbulent_viscous_acceleration_compressible_smagorinsky",
            "output_key": "viscous_accel",
            "state_map": {
                "rho": "rho",
                "u_laplacian": "u_laplacian",
                "nu_molecular": "nu_molecular",
                "Cs": "Cs",
                "Delta": "Delta",
                "strain_rate_magnitude": "strain_rate_magnitude",
            },
            "implied_maker": implied_viscous_acceleration_compressible,
            "residual_basename": "turbulent_viscous_acceleration_compressible_smagorinsky/law_momentum_compressible_newtonian_laplacian",
            "include_ref_delta": True,
        },
    ],
}


# Best-effort policy: these laws currently have no law-linked implied row because a
# stable constitutive/scaling rearrangement is not encoded in the monitor registry.
_LAW_IMPLIED_UNSUPPORTED_REASONS: Dict[str, str] = {
    "laplace_equation": "no explicit constitutive/scaling term to rearrange",
    "poisson_equation": (
        "source is a direct law argument, not a separate material property; "
        "f_implied = -eps*phi_laplacian is just the law rearranged"
    ),
    "helmholtz_equation": (
        "kL is a domain parameter, not derived from a catalog closure; "
        "ratio -phi_laplacian/phi is undefined at wave nodes (phi=0)"
    ),
    "schrodinger_steady": (
        "division by psi is undefined at wavefunction nodes; "
        "no general catalog model for spatially-varying potential V"
    ),
    "laplace_beltrami": "metric/geometry operators require chart-specific closure treatment",
    "mass_incompressible": "constraint law (divergence-free) has no direct constitutive target",
    "euler_momentum": (
        "law is rho-normalized (p* = p/(rho_ref U^2)); rho is not an argument; "
        "inversion yields rho*=1 everywhere by construction; "
        "EOS density check belongs to mass_compressible when solving compressible Euler"
    ),
    "darcy_flow": (
        "division by |grad_p|^2 is unstable where pressure gradient vanishes; "
        "da*L^2/mu is already fully determined from law inputs"
    ),
    "brinkman_extension": (
        "mu_eff definition is debated in literature (mu, mu/sqrt(eps), etc.); "
        "recovery requires per-component division of a vector equation"
    ),
    "viscous_dissipation": (
        "ratio Phi/Phi_calc violates no-division policy; "
        "law IS the source term and has no separate conservation residual form"
    ),
    "faraday_law": (
        "conductivity belongs to Ohm's law (J=sigma*E), not Faraday's law; "
        "sigma is not recoverable from E_curl and B_t alone"
    ),
}


@dataclass(frozen=True)
class LawImpliedCheck:
    """
    Law-linked constitutive check for a (custom or built-in) law, mirroring the built-in rows.

    - ``model``: ``Models.<name>`` or a name registered with :func:`moju.registry.register_model`.
    - ``output_key``: state key of the model output (used for ``ref_delta``).
    - ``state_map``: model argument -> state key; keys are resolved through the law ``state_map``
      when the law maps the same argument name.
    - ``implied_maker(law_state_map) -> implied_fn(state, constants)``: recovers the model output
      from the law terms (see :func:`implied_by_projection`).
    - ``residual_basename``: defaults to ``"<model>/law_<law_name>"``.
    """

    model: str
    output_key: str
    state_map: Dict[str, str]
    implied_maker: Callable[[Dict[str, str]], Callable[..., Any]] = field(repr=False, compare=False)
    residual_basename: Optional[str] = None
    include_ref_delta: bool = True

    def to_row(self, law_name: str) -> Dict[str, Any]:
        return {
            "category": "constitutive",
            "name": self.model,
            "output_key": self.output_key,
            "state_map": dict(self.state_map),
            "implied_maker": self.implied_maker,
            "residual_basename": self.residual_basename or f"{self.model}/law_{law_name}",
            "include_ref_delta": bool(self.include_ref_delta),
        }


_USER_LAW_IMPLIED_ROWS: Dict[str, List[LawImpliedCheck]] = {}


def register_law_implied_check(law_name: str, check: LawImpliedCheck) -> None:
    """
    Add a law-linked implied check for ``law_name`` (custom laws match on the spec ``name``).

    Merged by :func:`merge_law_implied_audit_specs` after the built-in rows whenever
    ``law_implied_audits`` is enabled. A check with the same ``residual_basename`` replaces the
    earlier registration.
    """
    if not isinstance(check, LawImpliedCheck):
        raise TypeError("check must be a LawImpliedCheck")
    rows = _USER_LAW_IMPLIED_ROWS.setdefault(str(law_name), [])
    bn = check.to_row(law_name)["residual_basename"]
    rows[:] = [r for r in rows if r.to_row(law_name)["residual_basename"] != bn] + [check]


def unregister_law_implied_checks(law_name: str) -> None:
    _USER_LAW_IMPLIED_ROWS.pop(str(law_name), None)


def _implied_rows_for(law_name: str) -> List[Dict[str, Any]]:
    rows = list(_LAW_IMPLIED_ROWS.get(law_name) or [])
    rows += [c.to_row(law_name) for c in _USER_LAW_IMPLIED_ROWS.get(law_name, [])]
    from moju.registry import law_record_or_none

    record = law_record_or_none(law_name)
    if record is not None and record.implied_check is not None:
        rows.append(record.implied_check.to_row(law_name))
    return rows


def implied_by_projection(lhs_arg: str, operator_arg: str, *, vector: bool = False) -> Callable[..., Any]:
    """
    ``implied_maker`` recovering a linear coefficient ``D`` from ``lhs = D * operator``.

    ``lhs_arg`` / ``operator_arg`` are law argument names (resolved through the law ``state_map``,
    falling back to state keys of the same name). Scalar fields use the pointwise ratio
    ``lhs / operator``; ``vector=True`` uses the least-squares projection over the last axis.
    Ill-conditioned points (``|operator|`` near zero) become NaN and are ignored by the score.
    """

    def maker(law_sm: Dict[str, str]) -> Callable[..., Any]:
        def implied_fn(state: Dict[str, Any], constants: Dict[str, Any]) -> Optional[jnp.ndarray]:
            lhs = _val(state, constants, law_sm, lhs_arg)
            if lhs is None:
                lhs = _state_or_const(state, constants, lhs_arg)
            op = _val(state, constants, law_sm, operator_arg)
            if op is None:
                op = _state_or_const(state, constants, operator_arg)
            if lhs is None or op is None:
                return None
            if vector:
                return _project_scalar_coefficient(lhs, op)
            return _safe_ratio(lhs, op)

        return implied_fn

    return maker


def list_laws_with_implied_diagnostics() -> Tuple[str, ...]:
    """Law registry names that contribute auto implied audits (built-in and registered)."""
    return tuple(sorted(set(_LAW_IMPLIED_ROWS) | set(_USER_LAW_IMPLIED_ROWS)))


def law_implied_unsupported_reasons() -> Dict[str, str]:
    """
    Best-effort coverage map for laws without auto implied rows.

    Returns law-name -> short reason. This documents intentional gaps in the
    law-linked implied registry rather than leaving them implicit.
    """
    return dict(_LAW_IMPLIED_UNSUPPORTED_REASONS)


def all_law_names() -> Tuple[str, ...]:
    """All public ``Laws.*`` registry names."""
    names = [
        n
        for n in dir(Laws)
        if not n.startswith("_") and callable(getattr(Laws, n))
    ]
    return tuple(sorted(names))


def classify_laws_for_implied_diagnostics() -> Dict[str, str]:
    """
    Law coverage map for auto implied constitutive diagnostics.

    Values are one of:
    - ``"supported"``: law has entries in ``_LAW_IMPLIED_ROWS``
    - ``"user_specified_only"``: law is intentionally unsupported in
      ``_LAW_IMPLIED_UNSUPPORTED_REASONS`` (user can add manual audits)
    - ``"unclassified"``: law is in ``Laws.*`` but absent from both maps
    """
    supported: Set[str] = set(_LAW_IMPLIED_ROWS.keys())
    unsupported: Set[str] = set(_LAW_IMPLIED_UNSUPPORTED_REASONS.keys())
    out: Dict[str, str] = {}
    for n in all_law_names():
        if n in supported:
            out[n] = "supported"
        elif n in unsupported:
            out[n] = "user_specified_only"
        else:
            out[n] = "unclassified"
    return out


def list_unclassified_laws_for_implied_diagnostics() -> Tuple[str, ...]:
    """``Laws.*`` names missing from both supported and unsupported implied maps."""
    cls = classify_laws_for_implied_diagnostics()
    return tuple(sorted(n for n, c in cls.items() if c == "unclassified"))


def supported_auto_implied_laws_for(
    laws_spec: Sequence[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """
    For selected laws, return ``(supported, user_specified_only)`` names.

    ``supported`` are those that auto-prepend implied constitutive rows.
    ``user_specified_only`` are intentionally unsupported laws where users should
    provide explicit constitutive audit specs.
    """
    selected = {
        str(law.get("name") or "")
        for law in laws_spec
        if isinstance(law, dict) and str(law.get("name") or "")
    }
    cls = classify_laws_for_implied_diagnostics()
    for n in _USER_LAW_IMPLIED_ROWS:
        cls[n] = "supported"
    supported = sorted(n for n in selected if cls.get(n) == "supported")
    manual = sorted(n for n in selected if cls.get(n) == "user_specified_only")
    return supported, manual


def effective_audit_specs_for_fragment(d: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return ``(constitutive_audit, [])``: law-linked rows (when ``law_implied_audits`` is true)
    merged with the fragment constitutive list. Second element is always empty (legacy
    ``scaling_audit`` removed). Used by Studio dependency planning.
    """
    lic, _lis = merge_law_implied_audit_specs(
        d.get("laws") or [],
        enabled=bool(d.get("law_implied_audits", True)),
    )
    frag_c = list(d.get("constitutive_audit") or [])
    mc, rc = merge_fragment_law_implied_audit_specs(lic, frag_c)
    return mc + rc, []


def merge_law_implied_audit_specs(
    laws_spec: Sequence[Dict[str, Any]],
    *,
    enabled: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build extra ``constitutive_audit`` dict rows for :class:`ResidualEngine` from the selected laws.

    Rows include ``implied_fn`` (not JSON-serializable) and ``residual_basename`` for unique
    log keys. When ``enabled`` is False, returns ``([], [])``
    (second list is always empty; kept for call-site compatibility).
    """
    if not enabled:
        return [], []
    constitutive: List[Dict[str, Any]] = []
    seen_basenames: set[str] = set()

    for law in laws_spec:
        law_name = str(law.get("name") or "")
        rows = _implied_rows_for(law_name)
        if not rows:
            continue
        law_sm = dict(law.get("state_map") or {})
        for row in rows:
            basename = str(row["residual_basename"])
            if basename in seen_basenames:
                continue
            seen_basenames.add(basename)
            implied_maker = row.get("implied_maker")
            if implied_maker is None:
                raise ValueError(
                    f"law_implied row for {law_name!r} missing implied_maker"
                )
            # Resolve catalog state keys through the law state_map when present
            # (e.g. law maps ``re`` → ``Re`` so Models.* looks up ``Re``).
            raw_sm = dict(row["state_map"])
            resolved_sm = {
                str(arg): str(law_sm.get(str(arg), src)) for arg, src in raw_sm.items()
            }
            d: Dict[str, Any] = {
                "name": row["name"],
                "output_key": row["output_key"],
                "state_map": resolved_sm,
                "residual_basename": basename,
                "include_ref_delta": bool(row.get("include_ref_delta", True)),
            }
            d["implied_fn"] = implied_maker(law_sm)
            if row["category"] != "constitutive":
                raise ValueError(
                    f"law_implied row for {law_name!r} has category {row['category']!r}; "
                    "only constitutive is supported."
                )
            constitutive.append(d)

    return constitutive, []


def merge_fragment_law_implied_audit_specs(
    prepended: List[Dict[str, Any]],
    from_config: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return ``(prepended, extras)``. Rows in ``from_config`` that declare the same
    ``residual_basename`` as a prepended law-linked row are dropped (legacy duplicate
    suppression); all other config rows are kept in ``extras``.
    """
    prep_bn = {str(r["residual_basename"]) for r in prepended if r.get("residual_basename")}
    extras: List[Dict[str, Any]] = []
    for d in from_config:
        bn = d.get("residual_basename")
        if bn and str(bn) in prep_bn:
            continue
        extras.append(d)
    return list(prepended), extras
