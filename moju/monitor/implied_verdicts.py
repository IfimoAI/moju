"""
Implied-parameter verdicts and coarse-grid warning (Moju 2.6.0 §3).

Implied parameters are governing parameters (such as viscosity) inferred pointwise
from the field and compared with their declared values — coefficients of the
governing equations, not a turbulence or eddy viscosity. API names unchanged.

Opt-in companion to ``implied_error_estimates``: additive meta / report fields only.
Defaults leave legacy paths unchanged when estimates are off.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Mapping, Optional, Tuple

import jax.numpy as jnp
import numpy as np

# Small-int codes (stable for JSON / tests)
VERDICT_NOT_IDENTIFIABLE = 0
VERDICT_UNRELIABLE = 1
VERDICT_CONSISTENT = 2
VERDICT_DEPARTS = 3

VERDICT_NAMES = {
    VERDICT_NOT_IDENTIFIABLE: "not_identifiable",
    VERDICT_UNRELIABLE: "unreliable",
    VERDICT_CONSISTENT: "consistent_within_error",
    VERDICT_DEPARTS: "departs_beyond_error",
}

DEFAULT_COARSE_RHO = 0.5
DEFAULT_COARSE_F = 0.25


class MojuCoarseGridWarning(UserWarning):
    """Raised when a large fraction of finite points have wide relative error bars."""


def dtype_tau(dtype: Any) -> float:
    dt = np.dtype(jnp.dtype(dtype) if hasattr(jnp, "dtype") else dtype)
    if dt == np.dtype(np.float32):
        return 1e-7
    return 1e-15


def resolve_declared_parameter(
    constants: Mapping[str, Any],
    *,
    law_name: Optional[str] = None,
) -> Optional[float]:
    """Best-effort declared material value for verdict comparisons."""
    name = str(law_name or "")
    keys_by_law = {
        "burgers_equation": ("nu", "viscosity", "nu_decl"),
        "fourier_conduction": ("alpha", "kappa", "diffusivity"),
        "momentum_navier_stokes": ("mu", "viscosity"),
        "stokes_flow": ("mu", "viscosity"),
    }
    ordered = list(keys_by_law.get(name, ())) + [
        "nu",
        "alpha",
        "mu",
        "viscosity",
        "nu_decl",
        "kappa",
    ]
    # Reynolds → μ = 1/Re when U=L=ρ=1 frame (common TG tests)
    for key in ordered:
        if key in constants and constants[key] is not None:
            try:
                return float(constants[key])
            except (TypeError, ValueError):
                continue
    if "re" in constants or "Re" in constants:
        re = constants.get("re", constants.get("Re"))
        try:
            re_f = float(re)
            if re_f != 0.0:
                return 1.0 / re_f
        except (TypeError, ValueError):
            pass
    return None


def compute_verdicts(
    value: Any,
    error_half_width: Any,
    truncation_reliable: Any,
    identifiable: Any,
    nu_decl: float,
) -> Tuple[jnp.ndarray, Dict[str, Any]]:
    """
    Per-point verdict codes and summary counts (§3).

    Identifiable = active (legacy) gate mask. Unreliable = identifiable but not
    ``truncation_reliable`` or non-finite ``Y`` / value.
    """
    v = jnp.asarray(value)
    y = jnp.asarray(error_half_width)
    rel = jnp.asarray(truncation_reliable, dtype=bool)
    ident = jnp.asarray(identifiable, dtype=bool)
    decl = float(nu_decl)

    finite = jnp.isfinite(v) & jnp.isfinite(y)
    inside = jnp.abs(v - decl) <= y
    codes = jnp.full(v.shape, VERDICT_NOT_IDENTIFIABLE, dtype=jnp.int8)
    codes = jnp.where(ident & (~rel | ~finite), jnp.int8(VERDICT_UNRELIABLE), codes)
    codes = jnp.where(ident & rel & finite & inside, jnp.int8(VERDICT_CONSISTENT), codes)
    codes = jnp.where(ident & rel & finite & (~inside), jnp.int8(VERDICT_DEPARTS), codes)

    summary = {
        "nu_decl": decl,
        "n_not_identifiable": int(jnp.sum(codes == VERDICT_NOT_IDENTIFIABLE)),
        "n_unreliable": int(jnp.sum(codes == VERDICT_UNRELIABLE)),
        "n_consistent_within_error": int(jnp.sum(codes == VERDICT_CONSISTENT)),
        "n_departs_beyond_error": int(jnp.sum(codes == VERDICT_DEPARTS)),
        "n_total": int(codes.size),
    }
    n_id_rel = int(jnp.sum(ident & rel & finite))
    summary["n_identifiable_reliable"] = n_id_rel
    if n_id_rel > 0:
        summary["fraction_consistent_among_identifiable_reliable"] = (
            summary["n_consistent_within_error"] / n_id_rel
        )
        summary["fraction_departs_among_identifiable_reliable"] = (
            summary["n_departs_beyond_error"] / n_id_rel
        )
    else:
        summary["fraction_consistent_among_identifiable_reliable"] = float("nan")
        summary["fraction_departs_among_identifiable_reliable"] = float("nan")
    return codes, summary


def coarse_grid_warning_stats(
    value: Any,
    error_half_width: Any,
    *,
    rho: float = DEFAULT_COARSE_RHO,
    f: float = DEFAULT_COARSE_F,
) -> Dict[str, Any]:
    """
    Fraction of finite points with ``Y / max(|ν̃|, τ) > ρ``; trigger if fraction ``> f``.
    """
    v = jnp.asarray(value)
    y = jnp.asarray(error_half_width)
    tau = dtype_tau(v.dtype)
    finite = jnp.isfinite(v) & jnp.isfinite(y)
    n_points = int(jnp.sum(finite))
    if n_points == 0:
        return {
            "triggered": False,
            "fraction": float("nan"),
            "rho": float(rho),
            "f": float(f),
            "n_points": 0,
            "n_wide": 0,
        }
    wide = finite & (y / jnp.maximum(jnp.abs(v), tau) > float(rho))
    n_wide = int(jnp.sum(wide))
    fraction = n_wide / n_points
    triggered = bool(fraction > float(f))
    return {
        "triggered": triggered,
        "fraction": float(fraction),
        "rho": float(rho),
        "f": float(f),
        "n_points": n_points,
        "n_wide": n_wide,
    }


def emit_coarse_grid_warning(stats: Mapping[str, Any], *, stacklevel: int = 2) -> None:
    if not stats.get("triggered"):
        return
    warnings.warn(
        (
            f"Moju coarse-grid warning: fraction of finite points with "
            f"Y/|ν̃| > {stats.get('rho')} is {stats.get('fraction'):.3f} "
            f"(threshold f={stats.get('f')}, n={stats.get('n_points')}). "
            "Error bars may be uninformative on this grid."
        ),
        MojuCoarseGridWarning,
        stacklevel=stacklevel,
    )


def enrich_debug_with_verdicts(
    debug: Dict[str, Any],
    *,
    constants: Mapping[str, Any],
    law_name: Optional[str] = None,
    rho: float = DEFAULT_COARSE_RHO,
    f: float = DEFAULT_COARSE_F,
    emit_warning: bool = True,
) -> Dict[str, Any]:
    """Attach verdict + coarse-grid fields when estimate arrays are present."""
    if "error_half_width" not in debug or "truncation_reliable" not in debug:
        return debug
    value = debug.get("value", debug.get("nu_star_pointwise", debug.get("implied_value")))
    # Prefer estimate value if present under common keys
    if value is None and "error_provenance" in debug:
        # Some paths only store Y; require an explicit value
        return debug
    # Closure debug often stores estimate value separately after enrich
    if "error_half_width" in debug and value is None:
        # Try nested meta
        value = debug.get("beta")
    # After enrich_implied_debug, value isn't always copied — callers should set it.
    # Fall back: skip verdicts if no value.
    est_value = debug.get("implied_error_value", value)
    if est_value is None:
        return debug

    nu_decl = resolve_declared_parameter(constants, law_name=law_name)
    if nu_decl is None:
        out = dict(debug)
        out["verdict_summary"] = {"skipped": "no_declared_parameter"}
        return out

    ident = debug.get("identifiable_mask", debug.get("identifiable", True))
    if isinstance(ident, (bool, np.bool_)) or (
        hasattr(ident, "shape") and getattr(ident, "ndim", 0) == 0
    ):
        ident_arr = jnp.full(jnp.asarray(est_value).shape, bool(ident))
    else:
        ident_arr = jnp.asarray(ident, dtype=bool)

    codes, summary = compute_verdicts(
        est_value,
        debug["error_half_width"],
        debug["truncation_reliable"],
        ident_arr,
        nu_decl,
    )
    cg = coarse_grid_warning_stats(
        est_value, debug["error_half_width"], rho=rho, f=f
    )
    if emit_warning:
        emit_coarse_grid_warning(cg, stacklevel=3)
    out = dict(debug)
    out["verdict_per_point"] = codes
    out["verdict_summary"] = summary
    out["coarse_grid_warning"] = cg
    return out
