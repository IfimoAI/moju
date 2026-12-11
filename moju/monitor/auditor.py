"""
ResidualEngine: residuals for governing laws, optional groups (dimensionless numbers), constitutive audits, and data comparison in eval.

- compute_residuals(..., state_ref=None, run_mode=\"training\"|\"eval\", ...)
- build_loss: cascaded **R_eff** over laws only (training); **R_eff** matches logged ``rms`` (see below).
- audit / visualize: governing **laws/** use RMS **R_eff** for admissibility; nondimensional
  **constitutive/.../implied_delta** and **ref_delta** use worst-point ``max |δ|`` (logged as ``r_max``)
  for admissibility while ``rms`` stays RMS for training plots and ``build_loss``. Constitutive
  category rolls up with **minimum**; laws with geometric mean. Overall training score is
  ``min(laws, constitutive)``.

Constitutive audits are tied to Models.* functions via
**ref_delta** and **implied_delta**.
**implied_delta** is the model-normalised fractional residual
``(F(pred) - implied) / (|F(pred)| + eps)`` (see
``moju.monitor.closure_registry.compute_implied_delta_with_debug``); ``ref_delta`` keeps a
symmetric / reference normalisation. Both are nondimensional by construction. Logged
``rms`` per key is
**R_eff** = **RMS_δ(r)** = √(mean(r²)+δ²) with tiny **δ²** = :data:`R_EFF_RMS_JITTER_SQ` (AD-smooth at **r=0**).
With default **p** = :data:`R_EFF_Q_POWER` (**0**, plain smooth RMS), **Q** is not used.
Nonzero **p** multiplies **RMS_δ** by **Q^p**, **Q** = RMS(m)/mean(m), **m_i** = sqrt(r_i²+ε²); **Q=1** when magnitudes are
uniform across collocation points or for a single point. Set globally via :func:`configure_r_eff`.
**R_norm** = **R_eff**/scale_k.
Default **law_scale_mode="auto"** sets governing **laws/** **scale_k** from term-balance RMS (floor :data:`DEFAULT_NONDIM_R_NORM_SCALE_K`);
closure **implied_delta** / **ref_delta** stay fixed **≈ 1e-2**. Path B **state_units="dimensional"** runs groups on SI state then
:func:`moju.piratio.nondim.dimensional_to_nd`. Other **constitutive/** residuals and **data/** use state-derived scales.
Optional ``audit(..., r_ref=...)`` overrides **scale_k** per key. Log entries include **scale_source** and optional **nondim_scale_source**.
:func:`admissibility_level` maps scores in ``[0, 1]`` to four bands (see its docstring). Metrics are
consistency indicators, not certification.
"""

from __future__ import annotations

import datetime
import inspect
import math
import warnings
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

import jax
import jax.numpy as jnp

from moju.piratio.groups import Groups
from moju.piratio.laws import Laws
from moju.piratio.nondim import NondimScales, dimensional_to_nd
from moju.monitor.closure_registry import (
    MODEL_FNS,
    compute_implied_delta,
    compute_implied_delta_with_debug,
    compute_ref_delta,
    get_group_fn,
)
from moju.monitor.derived_state_chain import all_ref_keys_from_chain, keys_produced_by_chain
from moju.monitor.model_derived_registry import enrich_derived_state_from_constitutive_audits
from moju.monitor.law_implied_diagnostics import (
    is_not_identifiable,
    materialize_identifiability_meta,
    merge_fragment_law_implied_audit_specs,
    merge_law_implied_audit_specs,
    supported_auto_implied_laws_for,
)
from moju.monitor.law_group_inference import (
    build_law_spec_identity,
    implied_group_specs_for_laws,
    merge_implied_groups_first,
)
from moju.monitor.law_scale_recipes import characteristic_law_scale_k
from moju.monitor.nondim_inference import infer_nondim_scales
from moju.monitor.nondim_scales_parse import (
    merge_nondim_scales,
    nondim_scales_from_dict,
    nondim_scales_to_dict,
    validate_law_scale_mode,
    validate_state_units,
)
from moju.monitor.spatial_rnorm_panels import build_spatial_rnorm_panels_from_residuals
from moju.monitor.visualize_labels import pretty_category_name, pretty_residual_key

DEFAULT_VISUALIZE_TITLE_TRAINING = "Physics Admissibility Audit (model training)"
DEFAULT_VISUALIZE_TITLE_EVAL = "Physics Admissibility Audit (model evaluation)"
DEFAULT_VISUALIZE_TITLE_TEST = DEFAULT_VISUALIZE_TITLE_EVAL

# Constitutive fractional band edges (fraction, not percent) aligned with Consistency plot tiers.
CONSTITUTIVE_BAND_FRAC_HIGH = 0.001   # ±0.1%
CONSTITUTIVE_BAND_FRAC_MOD = 0.005    # ±0.5%
CONSTITUTIVE_BAND_FRAC_LOW = 0.01     # ±1%
CONSTITUTIVE_AXIS_PAD_FRAC = 0.015    # ±1.5% minimum Consistency plot y-axis half-width
# Exponent on imbalance **Q** in **R_eff** = RMS_δ(r)·Q**p** (see :func:`_r_eff_scalar`, :func:`configure_r_eff`).
# Default ``0``: **R_eff** reduces to plain **RMS_δ(r)** without computing **Q**.
R_EFF_Q_POWER = 0.0
# Jitter inside **RMS_δ(r)** = sqrt(mean(r^2) + δ²) so **R_eff** is smooth in autodiff at r=0.
R_EFF_RMS_JITTER_SQ = 1e-20
# Logged ``scale_k`` for **laws/** and nondimensional **implied_delta** / **ref_delta** (R_norm denominator).
DEFAULT_NONDIM_R_NORM_SCALE_K = 1e-2


def _admissibility_at_fraction(
    p: float, *, scale_k: float = DEFAULT_NONDIM_R_NORM_SCALE_K
) -> float:
    """Admissibility when uniform fractional RMS error equals ``p`` (``R_norm = p / scale_k``)."""
    return 1.0 / (1.0 + p / scale_k)


# Admissibility tier cutoffs derived from constitutive band fractions at default ``scale_k``.
ADM_HIGH_THRESHOLD = _admissibility_at_fraction(CONSTITUTIVE_BAND_FRAC_HIGH)
ADM_MODERATE_THRESHOLD = _admissibility_at_fraction(CONSTITUTIVE_BAND_FRAC_MOD)
ADM_LOW_THRESHOLD = _admissibility_at_fraction(CONSTITUTIVE_BAND_FRAC_LOW)


def configure_r_eff(*, q_power: float = 0.0) -> None:
    """Set global **Q**-imbalance exponent **p** in **R_eff** = RMS_δ(r)·Qᵖ.

    - **p = 0** (default constant): plain smooth RMS **RMS_δ(r)** — no imbalance term.
    - **p > 0** e.g. **2**: restores hotspot-sensitive imbalance (prior default behaviour).

    Updates :data:`R_EFF_Q_POWER` here and mirrors to :mod:`moju.torch._r_eff` when importable.

    Parameters
    ----------
    q_power:
        Exponent applied to ``Q``. Must be nonnegative for typical use.
    """
    global R_EFF_Q_POWER  # noqa: PLW0603
    R_EFF_Q_POWER = float(q_power)
    try:
        import moju.torch._r_eff as _tr_eff

        _tr_eff.R_EFF_Q_POWER = float(q_power)
    except ImportError:
        pass


def _normalize_visualize_mode(mode: str) -> str:
    """Map legacy ``mode='test'`` to ``'eval'`` (silent); otherwise return ``mode`` unchanged."""
    if mode == "test":
        return "eval"
    return mode


def _visualize_capitalize_first_word(title: str) -> str:
    """Ensure the first word starts with an uppercase letter (rest unchanged)."""
    t = title.strip()
    if not t:
        return t
    parts = t.split(None, 1)
    first = parts[0]
    if not first:
        return t
    head = first[0].upper() + first[1:] if len(first) > 1 else first.upper()
    return head + (" " + parts[1] if len(parts) > 1 else "")


def _resolve_visualize_figure_title(mode: str, figure_title: Optional[str]) -> str:
    """Figure title for :func:`visualize`; non-empty ``figure_title`` overrides mode default."""
    if figure_title is not None and str(figure_title).strip():
        return _visualize_capitalize_first_word(str(figure_title).strip())
    if mode == "training":
        return _visualize_capitalize_first_word(DEFAULT_VISUALIZE_TITLE_TRAINING)
    return _visualize_capitalize_first_word(DEFAULT_VISUALIZE_TITLE_EVAL)


def _state_key_suggests_law_fd_fill(key: str) -> bool:
    """True if missing key may be fillable via fill_law_fd (derived law input)."""
    if key.endswith("_laplacian") or key.endswith("_grad") or key.endswith("_tt"):
        return True
    if key.endswith("_t") and not key.endswith("_tt"):
        return True
    return key == "u_grad"


def _string_placeholder_like(v: Any, *, key: str, arg_name: str) -> bool:
    """Best-effort check for UI placeholders accidentally saved as strings."""
    if not isinstance(v, str):
        return False
    s = v.strip()
    if not s:
        return True
    low = s.lower()
    if low in {"none", "null", "nan", "na"}:
        return True
    return s == key or s == arg_name


def _kwargs_from_state(
    state: Dict[str, Any],
    constants: Dict[str, Any],
    state_map: Dict[str, str],
    *,
    law_context: Optional[str] = None,
) -> Dict[str, Any]:
    """Build kwargs for a law/group from state_map (arg_name -> state_key)."""
    out = {}
    for arg_name, key in state_map.items():
        val = state.get(key)
        if _string_placeholder_like(val, key=key, arg_name=str(arg_name)):
            val = None
        if val is None:
            val = constants.get(key)
            if _string_placeholder_like(val, key=key, arg_name=str(arg_name)):
                val = None
        if val is None:
            msg = f"Key {key!r} not found in state or constants (arg {arg_name})"
            if law_context is not None:
                msg += f" (law {law_context!r})"
                if _state_key_suggests_law_fd_fill(key):
                    msg += (
                        " — on Path B, enable auto_path_b_derivatives=True (FD) or pass "
                        "PathBGridConfig(diff_method='spectral', periodic=True) with fill_law_fd=True, "
                        "provide the primitive field (e.g. T for T_laplacian) and mesh coordinates "
                        "(x, and y/z/t as needed); see moju.monitor.law_fd_recipes.LAW_FD_RECIPES. "
                        "The engine does not rename NPZ keys: use key `T` (or change law state_map), "
                        "not only Studio alias hints."
                    )
            raise KeyError(msg)
        if isinstance(val, str):
            msg = (
                f"Key {key!r} resolved to string value {val!r} (arg {arg_name})"
                " but laws expect numeric array-like inputs."
            )
            if law_context is not None:
                msg += f" (law {law_context!r})"
            raise TypeError(msg)
        out[arg_name] = val
    return out


def _get_fn(spec: Dict[str, Any], builtin_class: Any) -> Any:
    if spec.get("fn") is not None:
        return spec["fn"]
    name = spec["name"]
    if builtin_class is Groups:
        return get_group_fn(name)
    if builtin_class is Laws:
        from moju.registry import get_law

        return get_law(name).fn
    fn = getattr(builtin_class, name, None)
    if fn is None:
        raise KeyError(
            f"Unknown {builtin_class.__name__} entry {name!r}; pass a custom callable via the spec's 'fn' key"
        )
    return fn


def _evaluate_bound_check(
    check: Any,
    merged: Mapping[str, Any],
    constants: Mapping[str, Any],
) -> Tuple[jnp.ndarray, Dict[str, Any]]:
    """
    One-sided violation ``(relu(lower - v) + relu(v - upper)) / scale`` and a ``closure_debug`` row
    (``pred`` = value, ``implied`` = nearest admissible value). Raises ``KeyError`` if the value is missing.
    """
    if check.value_fn is not None:
        v = check.value_fn(dict(merged), dict(constants))
    else:
        v = merged.get(check.value_key)
        if v is None:
            v = constants.get(check.value_key)
    if v is None:
        raise KeyError(f"bound check {check.name!r}: value key {check.value_key!r} not found in state or constants")
    v = jnp.asarray(v)

    def _bound(b: Any) -> Optional[jnp.ndarray]:
        if b is None:
            return None
        if callable(b):
            return jnp.asarray(b(dict(merged), dict(constants)))
        return jnp.asarray(float(b))

    lo, hi = _bound(check.lower), _bound(check.upper)
    viol = jnp.zeros_like(v, dtype=jnp.result_type(v, jnp.float32))
    clamped = v
    if lo is not None:
        viol = viol + jax.nn.relu(lo - v)
        clamped = jnp.maximum(clamped, lo)
    if hi is not None:
        viol = viol + jax.nn.relu(v - hi)
        clamped = jnp.minimum(clamped, hi)
    viol = viol / float(check.scale)
    pred_b, impl_b = jnp.broadcast_arrays(v, clamped)
    debug = {
        "pred": pred_b,
        "implied": impl_b,
        "raw": pred_b - impl_b,
        "delta": viol,
        "mode": "bound",
        "output_key": check.value_key or check.name,
        "law_name": None,
        "category": "constitutive",
        "model_name": f"bound:{check.name}",
        "state_map": {},
    }
    return viol, debug


def _build_state(
    state_pred: Dict[str, Any],
    constants: Dict[str, Any],
    groups_spec: List[Dict],
) -> Dict[str, Any]:
    """Run group specs in order; write output_key into state."""
    state = dict(state_pred)
    merged = {**constants, **state}
    for spec in groups_spec:
        state_map = spec["state_map"]
        output_key = spec["output_key"]
        kwargs = _kwargs_from_state(merged, constants, state_map)
        fn = _get_fn(spec, Groups)
        state[output_key] = fn(**kwargs)
        merged[output_key] = state[output_key]
    return state


def _build_state_best_effort(
    state_pred: Dict[str, Any],
    constants: Dict[str, Any],
    groups_spec: List[Dict],
    *,
    log_skip: Callable[[str], None],
) -> Dict[str, Any]:
    """Best-effort group execution: skip groups whose inputs are unavailable."""
    state = dict(state_pred)
    merged = {**constants, **state}
    for spec in groups_spec:
        state_map = spec["state_map"]
        output_key = spec["output_key"]
        try:
            kwargs = _kwargs_from_state(merged, constants, state_map)
        except KeyError as err:
            log_skip(f"group:{spec.get('name')} skipped in best_effort_partial mode: {err}")
            continue
        fn = _get_fn(spec, Groups)
        state[output_key] = fn(**kwargs)
        merged[output_key] = state[output_key]
    return state


def _rms_scalar(x: jnp.ndarray) -> jnp.ndarray:
    a = jnp.asarray(x)
    if a.size == 0:
        return jnp.asarray(float("nan"))
    return jnp.sqrt(jnp.nanmean(jnp.square(a)))


def _r_max_scalar(x: jnp.ndarray) -> jnp.ndarray:
    """Worst-point magnitude ``max |r_i|`` over collocation points (NaN if empty)."""
    a = jnp.asarray(x).ravel()
    if a.size == 0:
        return jnp.asarray(float("nan"))
    return jnp.nanmax(jnp.abs(a))


def _r_eff_scalar(x: jnp.ndarray) -> jnp.ndarray:
    """
    Effective residual scalar **R_eff** for collocation-point residuals.

    **RMS_δ(r)** = ``sqrt(mean(r^2) + δ^2)`` with ``δ^2`` = :data:`R_EFF_RMS_JITTER_SQ` (negligible vs typical residuals;
    avoids a singular gradient of plain ``sqrt(mean(r^2))`` at **r = 0** in autodiff).

    With ``p`` = :data:`R_EFF_Q_POWER` (**0** by default), **R_eff** = **RMS_δ(r)**.
    For ``p ≠ 0``, let ``m_i = sqrt(r_i^2 + ε^2)`` with ε = :data:`_SCALE_EPS`, ``Q = RMS(m) / mean(m)`` (NaN-mean reductions),
    then ``R_eff = RMS_δ(r) * (Q ** p)``. For nonnegative ``m``, ``Q >= 1`` with equality iff all ``m_i`` are equal.
    For a single value (0-d or length-1), ``R_eff`` = ``RMS_δ(r)`` (``Q`` not applied).

    Override ``p`` globally with :func:`configure_r_eff`.
    """
    a = jnp.asarray(x).ravel()
    if a.size == 0:
        return jnp.asarray(float("nan"))
    jitter = jnp.asarray(R_EFF_RMS_JITTER_SQ, dtype=a.dtype)
    rms_r = jnp.sqrt(jnp.nanmean(jnp.square(a)) + jitter)
    p = float(R_EFF_Q_POWER)
    if p == 0.0 or a.size == 1:
        return rms_r
    eps = jnp.asarray(_SCALE_EPS, dtype=a.dtype)
    m = jnp.sqrt(jnp.square(a) + eps * eps)
    rms_m = jnp.sqrt(jnp.nanmean(jnp.square(m)))
    mean_m = jnp.nanmean(m)
    q = rms_m / mean_m
    return rms_r * jnp.power(q, p)


def admissibility_level(score: Optional[float]) -> str:
    """
    Map admissibility score in ``[0, 1]`` to a qualitative label (``Unknown`` if non-finite).

    Tier cutoffs align with constitutive Consistency bands (±0.1% / ±0.5% / ±1%) at default
    ``scale_k`` (:data:`ADM_HIGH_THRESHOLD`, :data:`ADM_MODERATE_THRESHOLD`,
    :data:`ADM_LOW_THRESHOLD`). High requires ``score >= ADM_HIGH_THRESHOLD`` (~90.9% at ±0.1%
    fractional RMS); Moderate and Low use inclusive lower bounds at ~66.7% and 50%.

    ``None`` maps to ``Incomplete`` (not assessable under ``nonfinite_policy=\"strict\"``;
    distinct from ``Not identifiable``).
    """
    if score is None:
        from moju.monitor.evaluation_coverage import TIER_INCOMPLETE

        return TIER_INCOMPLETE
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "Unknown"
    if not math.isfinite(s):
        return "Unknown"
    if s >= ADM_HIGH_THRESHOLD:
        return "High Admissibility"
    if s >= ADM_MODERATE_THRESHOLD:
        return "Moderate Admissibility"
    if s >= ADM_LOW_THRESHOLD:
        return "Low Admissibility"
    return "Non-Admissible"


def is_high_admissibility(score: float) -> bool:
    """True if ``score`` is finite and ``>= :data:`ADM_HIGH_THRESHOLD```."""
    return math.isfinite(score) and score >= ADM_HIGH_THRESHOLD


def _geom_mean_admissibility(values: Sequence[float]) -> float:
    """
    Geometric mean over finite scores only. If any finite value is <= 0, returns 0.0.
    If no finite values, returns NaN.
    """
    finite: List[float] = []
    for x in values:
        try:
            xf = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(xf):
            finite.append(xf)
    if not finite:
        return float("nan")
    if min(finite) <= 0.0:
        return 0.0
    return float(math.exp(sum(math.log(x) for x in finite) / len(finite)))


def _min_admissibility(values: Sequence[float]) -> float:
    """Minimum over finite scores only; returns NaN when no finite scores are present."""
    finite: List[float] = []
    for x in values:
        try:
            xf = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(xf):
            finite.append(xf)
    if not finite:
        return float("nan")
    return float(min(finite))


def _rms_per_key(
    residuals_flat: Dict[str, jnp.ndarray],
    *,
    to_python: bool = True,
) -> Dict[str, Any]:
    """Per-key **R_eff** (``rms`` in the log) via :func:`_r_eff_scalar`."""
    out: Dict[str, Any] = {}
    for key, arr in residuals_flat.items():
        r = _r_eff_scalar(arr)
        if to_python:
            out[key] = float(jax.device_get(r))
        else:
            out[key] = r
    return out


def _max_per_key(
    residuals_flat: Dict[str, jnp.ndarray],
    *,
    to_python: bool = True,
    scoring: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Per-key worst-point ``max |r|`` for worst-point keys only (``r_max`` in the log)."""
    out: Dict[str, Any] = {}
    for key, arr in residuals_flat.items():
        if not _key_uses_worst_point_admissibility(key, scoring):
            continue
        r = _r_max_scalar(arr)
        if to_python:
            out[key] = float(jax.device_get(r))
        else:
            out[key] = r
    return out


def _flatten_residual_dict(residuals: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
    flat: Dict[str, jnp.ndarray] = {}
    for category, content in residuals.items():
        # Skip non-residual sidecars (e.g. closure_debug carries raw pred/implied tensors
        # for the visualisation layer; they are not part of the audit residual flattening).
        if category in _RESIDUAL_SIDECAR_KEYS:
            continue
        if not isinstance(content, dict):
            if hasattr(content, "shape"):
                flat[category] = jnp.asarray(content)
            else:
                flat[category] = jnp.asarray(content)
            continue
        for name, arr in content.items():
            flat[f"{category}/{name}"] = jnp.asarray(arr)
    return flat


# Keys under residuals[*] that are sidecars (raw tensors for visualisation, etc.),
# excluded from flattening / RMS / admissibility logic.
_RESIDUAL_SIDECAR_KEYS: FrozenSet[str] = frozenset({"closure_debug"})


_SCALE_EPS = 1e-12


def _default_unit_scale_k(*, to_python: bool) -> float:
    """scale_k = :data:`DEFAULT_NONDIM_R_NORM_SCALE_K` + eps for nondimensional law / implied / ref residuals."""
    s = _SCALE_EPS + DEFAULT_NONDIM_R_NORM_SCALE_K
    return float(jax.device_get(jnp.asarray(s))) if to_python else float(s)


def _suffix_is_nd_closure(rest: str) -> bool:
    """True if flat tail is implied_delta or ref_delta (nondimensional closure residual)."""
    parts = rest.split("/")
    return bool(parts) and parts[-1] in ("implied_delta", "ref_delta")


def _key_uses_worst_point_admissibility(
    flat_key: str, scoring: Optional[Mapping[str, Any]] = None
) -> bool:
    """True when audit admissibility should use ``r_max`` (worst-point) instead of RMS.

    ``scoring`` maps flat keys to declared :class:`~moju.monitor.types.Scoring` (or its dict form);
    a declaration overrides the built-in rule.
    """
    if scoring and flat_key in scoring:
        decl = scoring[flat_key]
        metric = decl.get("metric") if isinstance(decl, Mapping) else getattr(decl, "metric", None)
        return metric == "worst_point"
    if "/" not in flat_key:
        return False
    prefix, rest = flat_key.split("/", 1)
    return prefix == "constitutive" and _suffix_is_nd_closure(rest)


def _state_derived_scale_per_key(
    flat_keys: Iterable[str],
    merged: Dict[str, Any],
    laws_spec: List[Dict[str, Any]],
    constitutive_audit: List[Dict[str, Any]],
    state_ref_built: Optional[Dict[str, Any]] = None,
    *,
    to_python: bool = True,
    law_scale_mode: str = "auto",
    nondim_scales: Optional[NondimScales] = None,
    constants: Optional[Dict[str, Any]] = None,
    scoring: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Per-key scale for ``R_norm = R_eff / scale_k`` (``R_eff`` in ``entry["rms"]``) stored on each log entry (``entry["scale"]``).

    Declared :class:`~moju.monitor.types.Scoring` wins (``scale``, or the 1e-2 gauge when
    ``dimensionless=True``; ``scale_source="declared"``). Otherwise governing **laws/** use
    ``law_scale_mode`` (**``auto``** term-balance by default, or **``fixed``** ≈ 1e-2).
    Nondimensional **implied_delta** / **ref_delta** under **constitutive/** stay fixed ≈ 1e-2.
    Other audit keys and **data/** use RMS of relevant state (or reference) fields.
    Optional ``r_ref`` in :func:`audit` overrides per key after logging.
    """
    out: Dict[str, float] = {}
    sources: Dict[str, str] = {}
    ref = state_ref_built if state_ref_built is not None else merged
    const = constants or {}
    mode = validate_law_scale_mode(law_scale_mode)
    law_spec_by_name = {str(s["name"]): s for s in laws_spec if "name" in s}
    declared = dict(scoring or {})

    for k in flat_keys:
        if k in declared:
            decl = declared[k]
            if decl.scale is not None:
                out[k] = float(decl.scale)
            else:
                out[k] = _default_unit_scale_k(to_python=to_python)
            sources[k] = "declared"
            continue
        if "/" not in k:
            out[k] = _default_unit_scale_k(to_python=to_python)
            sources[k] = "fixed"
            continue
        prefix, rest = k.split("/", 1)
        if prefix == "laws":
            law_name = rest
            if mode == "fixed":
                out[k] = _default_unit_scale_k(to_python=to_python)
                sources[k] = "fixed"
            else:
                spec = law_spec_by_name.get(law_name, {"name": law_name, "state_map": {}})
                sk, src = characteristic_law_scale_k(
                    law_name,
                    merged=merged,
                    constants=const,
                    law_spec=spec,
                    nondim_scales=nondim_scales,
                )
                out[k] = float(sk)
                sources[k] = src
            continue
        if prefix == "constitutive":
            if _suffix_is_nd_closure(rest):
                out[k] = _default_unit_scale_k(to_python=to_python)
                sources[k] = "fixed"
                continue
            name = rest.split("/")[0]
            spec = next(
                (
                    s
                    for s in constitutive_audit
                    if s.get("name") == name
                    or (s.get("residual_basename") or "").split("/")[0] == name
                ),
                None,
            )
            if spec is None:
                scale = _SCALE_EPS + _rms_scalar(jnp.asarray(1.0))
            else:
                state_map = spec.get("state_map") or {}
                output_key = spec.get("output_key")
                parts = []
                for sk in state_map.values():
                    if sk in merged:
                        parts.append(jnp.ravel(jnp.asarray(merged[sk])))
                if output_key and output_key in merged:
                    parts.append(jnp.ravel(jnp.asarray(merged[output_key])))
                ivk = spec.get("implied_value_key")
                if ivk and ivk in merged:
                    parts.append(jnp.ravel(jnp.asarray(merged[ivk])))
                if parts:
                    big = jnp.concatenate(parts)
                    scale = _SCALE_EPS + _rms_scalar(big)
                else:
                    scale = _SCALE_EPS + _rms_scalar(jnp.asarray(1.0))
            out[k] = float(jax.device_get(scale)) if to_python else float(scale)
            sources[k] = "state_derived"
            continue
        if prefix == "scaling":
            out[k] = _default_unit_scale_k(to_python=to_python)
            sources[k] = "fixed"
            continue
        if prefix == "data":
            state_key = rest
            if state_key in ref:
                v = jnp.asarray(ref[state_key])
                scale = _SCALE_EPS + _rms_scalar(jnp.ravel(v))
            else:
                scale = _SCALE_EPS + _rms_scalar(jnp.asarray(1.0))
            out[k] = float(jax.device_get(scale)) if to_python else float(scale)
            sources[k] = "state_derived"
            continue
        if prefix == "conservation":
            # Residual is max(ratio_mean, ratio_rms) already; keep scale_k = 1.
            out[k] = 1.0
            sources[k] = "conservation_floor"
            continue
        if prefix in ("boundary_conditions", "initial_conditions"):
            from moju.monitor.boundary_ic import get_bc_ic_scale

            e_floor = get_bc_ic_scale(k)
            if e_floor is not None and float(e_floor) > 0.0:
                out[k] = float(e_floor)
                sources[k] = "bc_ic_noise_floor"
                continue
            out[k] = _default_unit_scale_k(to_python=to_python)
            sources[k] = "fixed"
            continue
        out[k] = _default_unit_scale_k(to_python=to_python)
        sources[k] = "fixed"
    return out, sources


def build_loss(
    residual_dict: Dict[str, Any],
    option: str = "cascaded",
    law_weights: Optional[Dict[str, float]] = None,
) -> jnp.ndarray:
    """
    Weighted sum of per-law **R_eff** scalars (same reduction as ``compute_residuals`` logs under ``rms``).
    """
    if option != "cascaded":
        raise ValueError(f"Only option='cascaded' is implemented, got {option!r}")
    laws = residual_dict.get("laws", {})
    if not laws:
        return jnp.array(0.0)
    names = list(laws.keys())
    n = len(names)
    weights = law_weights or {}
    w = jnp.array([weights.get(name, 1.0 / n) for name in names])
    rms_vals = jnp.array([_r_eff_scalar(jnp.asarray(laws[name])) for name in names])
    return jnp.sum(w * rms_vals)


def _compute_log_step_metrics(
    log: List[Dict[str, Any]],
    r_ref: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Per-log-entry admissibility metrics (same rules as ``audit``), without mutating ``log``.

    Returns one dict per entry with keys: ``r_norm``, ``admissibility_score``,
    ``category_admissibility_score``, ``overall_admissibility_score``, and
    ``per_key_report`` (flat key -> {rms, r_norm, admissibility_score, admissibility_level,
    admissibility_metric, score_for_admissibility, optional r_max}).

    Field ``rms`` is **R_eff** (RMS) from :func:`compute_residuals`. For
    ``constitutive/.../implied_delta`` and ``ref_delta``, admissibility uses worst-point
    ``r_max`` when logged (fallback to ``rms`` for legacy logs). Other keys use ``rms``.

    Scale precedence per key: **r_ref** (if given) > entry ``scale`` > first-step RMS > 1.
    Category scores are **0** if any per-key admissibility in that category is non-finite.
    **laws**, **data**, and **scaling** categories use geometric mean; **constitutive** uses
    minimum when any worst-point keys are present, else geometric mean.

    **Overall admissibility:** for ``run_mode == \"training\"``, minimum of present **laws**
    and **constitutive** category scores. For ``run_mode == \"eval\"``, minimum finite present
    category score (missing categories are excluded). For legacy entries without ``run_mode``,
    minimum finite score across all present categories.
    """
    if not log:
        return []
    first_rms = log[0].get("rms", {})
    out: List[Dict[str, Any]] = []
    category_buckets = (
        "laws",
        "constitutive",
        "scaling",
        "data",
        "boundary_conditions",
        "initial_conditions",
        "conservation",
    )
    for entry in log:
        rms = entry.get("rms", {})
        r_max = entry.get("r_max") or {}
        entry_scale = entry.get("scale") or {}
        entry_scale_source = entry.get("scale_source") or {}
        entry_scoring = entry.get("scoring") or {}
        r_norm: Dict[str, float] = {}
        admissibility: Dict[str, float] = {}
        per_key_report: Dict[str, Any] = {}
        for k, v in rms.items():
            scale_src = entry_scale_source.get(k, "fixed")
            if r_ref is not None and k in r_ref and r_ref[k] is not None and r_ref[k] > 0:
                scale_k = r_ref[k]
                scale_src = "r_ref"
            elif k in entry_scale and entry_scale[k] is not None and entry_scale[k] > 0:
                scale_k = entry_scale[k]
            elif k in first_rms and first_rms[k] is not None and first_rms[k] > 0:
                scale_k = first_rms[k]
                scale_src = "first_rms_fallback"
            else:
                scale_k = 1.0
                scale_src = "fallback"
            if scale_k <= 0 or not math.isfinite(float(scale_k)):
                scale_k = 1.0
            try:
                rms_f = float(v)
            except (TypeError, ValueError):
                rms_f = float("nan")
            imp_score = None
            imp_map = entry.get("implied_scoring") or {}
            if isinstance(imp_map, dict) and k in imp_map and isinstance(imp_map[k], Mapping):
                imp_score = imp_map[k]
            if imp_score is not None:
                try:
                    v_eff = float(imp_score.get("v_eff", float("nan")))
                except (TypeError, ValueError):
                    v_eff = float("nan")
                metric = str(imp_score.get("admissibility_metric") or "max")
            elif _key_uses_worst_point_admissibility(k, entry_scoring):
                try:
                    v_max = float(r_max.get(k, float("nan")))
                except (TypeError, ValueError):
                    v_max = float("nan")
                if math.isfinite(v_max):
                    v_eff = v_max
                    metric = "max"
                elif math.isfinite(rms_f):
                    v_eff = rms_f
                    metric = "max"
                else:
                    v_eff = float("nan")
                    metric = "max"
            else:
                v_eff = rms_f
                metric = "rms"
            if not math.isfinite(v_eff):
                r_norm[k] = float("nan")
                admissibility[k] = float("nan")
            else:
                r_norm[k] = v_eff / scale_k
                if not math.isfinite(r_norm[k]):
                    admissibility[k] = float("nan")
                else:
                    admissibility[k] = 1.0 / (1.0 + r_norm[k])
            level = admissibility_level(admissibility[k])
            # Law-linked viscosity rows may mark themselves not identifiable.
            id_map = entry.get("implied_identifiability") or {}
            id_meta: Optional[Dict[str, Any]] = None
            if (
                isinstance(id_map, dict)
                and k.startswith("constitutive/")
                and k.endswith("/implied_delta")
            ):
                bn = k[len("constitutive/") : -len("/implied_delta")]
                meta = id_map.get(bn) if isinstance(id_map.get(bn), dict) else None
                if meta and (
                    is_not_identifiable(meta)
                ):
                    level = "Not identifiable"
                    id_meta = meta
            key_report: Dict[str, Any] = {
                "rms": v,
                "r_norm": r_norm[k],
                "admissibility_score": admissibility[k],
                "admissibility_level": level,
                "admissibility_metric": metric,
                "score_for_admissibility": v_eff,
                "scale_source": scale_src,
            }
            if k in r_max:
                key_report["r_max"] = r_max[k]
            if imp_score is not None:
                key_report["implied_metric"] = imp_score.get("implied_metric")
                key_report["implied_percentile"] = imp_score.get("implied_percentile")
                key_report["implied_noise_normalization"] = bool(
                    imp_score.get("implied_noise_normalization", False)
                )
                if imp_score.get("r_max_raw") is not None:
                    key_report["r_max_raw"] = imp_score.get("r_max_raw")
                    # Always surface raw worst-point alongside the scoring statistic.
                    key_report["r_max"] = imp_score.get("r_max_raw")
            if id_meta is not None:
                # Explicit per-key sidecar: never treat as passing; rollup skips this key.
                # Score is null (not 0.0 / NaN) so JSON exports stay strict-compliant.
                key_report["identifiability_status"] = "not_identifiable"
                key_report["admissibility_score"] = None
                key_report["excluded_fraction"] = id_meta.get("excluded_fraction")
                key_report["n_identifiable"] = id_meta.get("n_identifiable")
                key_report["n_total"] = id_meta.get("n_total")
                key_report["conditioning_threshold"] = id_meta.get("conditioning_threshold")
                key_report["fit_quality_threshold"] = id_meta.get("fit_quality_threshold")
                reason = id_meta.get("reason")
                if reason:
                    key_report["identifiability_reason"] = reason
            per_key_report[k] = key_report
        category_keys: Dict[str, List[str]] = {c: [] for c in category_buckets}
        for k in admissibility.keys():
            if "/" in k:
                prefix = k.split("/", 1)[0]
                if prefix in category_keys:
                    category_keys[prefix].append(k)
        category_scores: Dict[str, float] = {}
        id_map_entry = entry.get("implied_identifiability") or {}
        for cat, keys in category_keys.items():
            if not keys:
                continue
            vals: List[float] = []
            scored_keys: List[str] = []
            category_failed = False
            for kk in keys:
                # Skip not-identifiable implied rows — they must not zero the category.
                kr = per_key_report.get(kk) or {}
                if (
                    kr.get("identifiability_status") == "not_identifiable"
                    or kr.get("admissibility_level") == "Not identifiable"
                ):
                    continue
                if (
                    isinstance(id_map_entry, dict)
                    and kk.startswith("constitutive/")
                    and kk.endswith("/implied_delta")
                ):
                    bn = kk[len("constitutive/") : -len("/implied_delta")]
                    meta = id_map_entry.get(bn) if isinstance(id_map_entry.get(bn), dict) else None
                    if meta and is_not_identifiable(meta):
                        continue
                try:
                    vf = float(admissibility[kk])
                except (TypeError, ValueError):
                    category_failed = True
                    break
                if not math.isfinite(vf):
                    category_failed = True
                    break
                vals.append(vf)
                scored_keys.append(kk)
            if category_failed:
                category_scores[cat] = 0.0
            elif not vals:
                # Only not-identifiable keys in this category: omit from rollup.
                continue
            elif cat == "constitutive" and any(
                _key_uses_worst_point_admissibility(kk, entry_scoring) for kk in scored_keys
            ):
                category_scores[cat] = _min_admissibility(vals)
            else:
                category_scores[cat] = _geom_mean_admissibility(vals)
        cats_present = list(category_scores.keys())
        rm = entry.get("run_mode")
        if rm == "training":
            train_cats = [c for c in ("laws", "constitutive") if c in category_scores]
            if not train_cats:
                overall = float("nan")
            else:
                overall = _min_admissibility([float(category_scores[c]) for c in train_cats])
        elif rm == "eval":
            eval_vals = [
                float(vv)
                for vv in category_scores.values()
                if math.isfinite(float(vv))
            ]
            overall = _min_admissibility(eval_vals) if eval_vals else float("nan")
        else:
            # Legacy logs without ``run_mode``: all present categories.
            if not cats_present:
                overall = float("nan")
            else:
                overall = _min_admissibility([float(category_scores[c]) for c in cats_present])
        out.append(
            {
                "r_norm": r_norm,
                "admissibility_score": admissibility,
                "category_admissibility_score": category_scores,
                "overall_admissibility_score": overall,
                "per_key_report": per_key_report,
            }
        )
    return out


def _report_header() -> Dict[str, Any]:
    from moju import __version__
    from moju.monitor.tiers import tier_definition
    from moju.monitor.types import REPORT_SCHEMA_VERSION

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "moju_version": __version__,
        "tier_definition": tier_definition(),
    }


def _apply_implied_scoring_to_entry(
    entry: Dict[str, Any],
    residual_dict: Optional[Dict[str, Any]],
    *,
    constants: Optional[Mapping[str, Any]] = None,
    engine_defaults: Optional[Mapping[str, Any]] = None,
    implied_metric: Optional[str] = None,
    implied_percentile: Optional[float] = None,
    implied_noise_normalization: Optional[bool] = None,
) -> None:
    """
    Recompute ``entry['implied_scoring']`` / ``r_max`` from residual arrays when
    ``residual_dict`` provides constitutive ``implied_delta`` fields.
    """
    if residual_dict is None:
        if any(
            v is not None
            for v in (implied_metric, implied_percentile, implied_noise_normalization)
        ):
            warnings.warn(
                "audit(... implied_metric/percentile/noise_normalization=...) has no effect "
                "without last_residual_dict (cannot rebuild pointwise δ). "
                "Pass last_residual_dict=engine.last_residuals or set options on "
                "ResidualEngine / compute_residuals.",
                UserWarning,
                stacklevel=3,
            )
        return
    from moju import __version__ as _moju_version
    from moju.monitor.implied_scoring import (
        implied_scoring_settings_payload,
        resolve_implied_scoring_options,
        score_implied_delta_array,
    )

    flat = _flatten_residual_dict(residual_dict)
    closure_debug = residual_dict.get("closure_debug") or {}
    opts = resolve_implied_scoring_options(
        constants=constants,
        engine_defaults=engine_defaults,
        implied_metric=implied_metric,
        implied_percentile=implied_percentile,
        implied_noise_normalization=implied_noise_normalization,
    )
    settings = implied_scoring_settings_payload(opts, moju_version=_moju_version)
    entry["implied_scoring_settings"] = settings
    ms = dict(entry.get("monitor_settings") or {})
    ms["implied_scoring"] = settings
    entry["monitor_settings"] = ms
    r_max = dict(entry.get("r_max") or {})
    implied_scoring: Dict[str, Any] = {}
    for k, arr in flat.items():
        if not (str(k).startswith("constitutive/") and str(k).endswith("/implied_delta")):
            continue
        bn = str(k)[len("constitutive/") : -len("/implied_delta")]
        dbg = closure_debug.get(bn) if isinstance(closure_debug.get(bn), dict) else {}
        v_eff, r_max_raw, meta = score_implied_delta_array(arr, dbg, opts)
        r_max[k] = float(r_max_raw)
        implied_scoring[k] = {
            **meta,
            "r_max_raw": float(r_max_raw),
            "v_eff": float(v_eff) if math.isfinite(v_eff) else float("nan"),
        }
    if implied_scoring:
        entry["r_max"] = r_max
        entry["implied_scoring"] = implied_scoring


def _apply_evaluation_coverage_policy(
    report: Dict[str, Any],
    entry: Mapping[str, Any],
    *,
    policy: str,
    last_residual_dict: Optional[Dict[str, Any]] = None,
    eval_mask_label: Optional[str] = None,
) -> None:
    """Attach coverage records and apply ``nonfinite_policy`` to per-key / overall."""
    from moju.monitor.evaluation_coverage import (
        TIER_INCOMPLETE,
        aggregate_coverage,
        apply_nonfinite_policy_to_key,
        coverage_map_from_flat,
        is_incomplete_key,
        validate_nonfinite_policy,
    )

    policy = validate_nonfinite_policy(policy)
    cov_map: Dict[str, Any] = {}
    raw = entry.get("evaluation_coverage")
    if isinstance(raw, dict) and raw:
        cov_map = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    elif last_residual_dict is not None:
        flat: Dict[str, Any] = {}
        for cat, content in last_residual_dict.items():
            if cat == "closure_debug" or not isinstance(content, dict):
                continue
            for name, arr in content.items():
                flat[f"{cat}/{name}"] = arr
        cov_map = coverage_map_from_flat(
            flat,
            eval_mask_label=eval_mask_label
            or (entry.get("eval_mask") or {}).get("label"),
            mask_meta=entry.get("eval_mask") if isinstance(entry.get("eval_mask"), dict) else None,
            closure_debug=last_residual_dict.get("closure_debug")
            if isinstance(last_residual_dict.get("closure_debug"), dict)
            else None,
        )
    per_key = report.get("per_key") or {}
    incomplete_keys: List[str] = []
    for k, row in per_key.items():
        if not isinstance(row, dict):
            continue
        cov = cov_map.get(k)
        apply_nonfinite_policy_to_key(row, cov, policy=policy)
        if is_incomplete_key(row):
            incomplete_keys.append(str(k))
    if cov_map:
        report["evaluation_coverage"] = {
            "per_key": cov_map,
            "aggregate": aggregate_coverage(cov_map),
        }
        report["coverage_status"] = report["evaluation_coverage"]["aggregate"]["coverage_status"]
    report["nonfinite_policy"] = policy
    if policy == "strict" and incomplete_keys:
        report["overall_admissibility_score"] = None
        report["overall_admissibility_level"] = TIER_INCOMPLETE
        report["incomplete_keys"] = incomplete_keys
        # Drop incomplete keys from category numeric rollup already reflected via null scores;
        # recompute categories excluding Incomplete / Not identifiable.
        cats: Dict[str, float] = {}
        buckets: Dict[str, List[float]] = {
            "laws": [],
            "constitutive": [],
            "scaling": [],
            "data": [],
        }
        for k, row in per_key.items():
            if not isinstance(row, dict):
                continue
            if is_incomplete_key(row):
                continue
            if (
                row.get("admissibility_level") == "Not identifiable"
                or row.get("identifiability_status") == "not_identifiable"
            ):
                continue
            if "/" not in k:
                continue
            prefix = k.split("/", 1)[0]
            if prefix not in buckets:
                continue
            try:
                vf = float(row.get("admissibility_score"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(vf):
                continue
            buckets[prefix].append(vf)
        for cat, vals in buckets.items():
            if not vals:
                continue
            if cat == "constitutive":
                cats[cat] = _min_admissibility(vals)
            else:
                cats[cat] = _geom_mean_admissibility(vals)
        report["per_category"] = cats


def audit(
    log: List[Dict[str, Any]],
    r_ref: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    *,
    export_dir: Optional[str] = None,
    save_residuals: bool = False,
    last_residual_dict: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    model_id: Optional[str] = None,
    implied_metric: Optional[str] = None,
    implied_percentile: Optional[float] = None,
    implied_noise_normalization: Optional[bool] = None,
    constants: Optional[Mapping[str, Any]] = None,
    regions: Any = None,
    region_names: Optional[Mapping[Any, str]] = None,
    region_min_points: Optional[int] = None,
    nonfinite_policy: Optional[str] = None,
    eval_mask_label: Optional[str] = None,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Physics admissibility from logged **R_eff** (field ``rms``) and scales.

    **R_norm** uses ``R_eff / scale_k`` where each entry's ``rms`` is **R_eff** (for default ``p``: **RMS_δ(r)**; otherwise **R_eff** = RMS_δ(r)·Q^p with ``p`` = :data:`R_EFF_Q_POWER`, see :func:`configure_r_eff`) from
    :func:`compute_residuals` (see :func:`_r_eff_scalar`). ``scale_k`` comes from each entry's ``scale`` when
    positive, else the first step's RMS fallback, else 1. **ResidualEngine** logs default
    ``scale_k ≈ 1.0×10⁻²`` for **laws/** and nondimensional **implied_delta** / **ref_delta** keys;
    other residuals and **data/** use state-derived scales. Optional **r_ref** (flat key → positive
    float) overrides ``scale_k`` for those keys. Per-key **admissibility_score** is
    ``1 / (1 + R_norm)`` when finite.

    Reporting uses three levels (no extra aggregation API): (1) per residual key in
    ``per_key``; (2) category rollup — geometric mean for **laws**, **data**, and **scaling**;
    **minimum** for **constitutive** when worst-point closure keys are present (else geometric
    mean) — ``per_category`` keys ``laws``, ``constitutive``, ``scaling``, ``data`` — only when
    **every** per-key admissibility in that category is finite; if any key is non-finite
    (NaN/Inf) or non-numeric, the category score is **0** (inadmissible for that bucket); empty
    categories omitted; (3) **overall** score — for ``run_mode == \"training\"``, minimum of
    present **laws** and **constitutive** category scores; for ``run_mode == \"eval\"``, minimum
    finite present category score (missing categories excluded); for legacy entries without
    ``run_mode``, minimum finite score across all present categories.

    Optional ``regions`` / ``region_names`` / ``region_min_points`` (per-call > any
    ``region_results`` already on the log from the engine) recompute per-region tables
    when ``last_residual_dict`` is provided. Global scores are unchanged.

    The returned dict includes ``monitor_run_mode`` from the last log entry when present, plus
    ``schema_version`` (:data:`moju.monitor.types.REPORT_SCHEMA_VERSION`), ``moju_version``, and
    ``tier_definition`` (:data:`moju.monitor.tiers.TIER_DEFINITION`).
    """
    if not log:
        empty = {
            **_report_header(),
            "per_key": {},
            "overall_admissibility_score": 0.0,
            "overall_admissibility_level": "Non-Admissible",
        }
        from moju.monitor.results_layers import attach_results_architecture

        return attach_results_architecture(empty, profile=profile)
    if any(
        v is not None
        for v in (implied_metric, implied_percentile, implied_noise_normalization)
    ):
        _apply_implied_scoring_to_entry(
            log[-1],
            last_residual_dict,
            constants=constants if constants is not None else (log[-1].get("constants") or {}),
            implied_metric=implied_metric,
            implied_percentile=implied_percentile,
            implied_noise_normalization=implied_noise_normalization,
        )
    # Ensure scoring-settings provenance is present even when audit does not re-score.
    if log[-1].get("implied_scoring_settings") is None:
        from moju import __version__ as _moju_version
        from moju.monitor.implied_scoring import (
            implied_scoring_settings_payload,
            resolve_implied_scoring_options,
        )

        _ms = log[-1].get("monitor_settings") or {}
        if isinstance(_ms.get("implied_scoring"), dict):
            log[-1]["implied_scoring_settings"] = dict(_ms["implied_scoring"])
        else:
            _opts = resolve_implied_scoring_options(
                constants=constants if constants is not None else (log[-1].get("constants") or {}),
                implied_metric=implied_metric,
                implied_percentile=implied_percentile,
                implied_noise_normalization=implied_noise_normalization,
            )
            log[-1]["implied_scoring_settings"] = implied_scoring_settings_payload(
                _opts, moju_version=_moju_version
            )

    # Per-call regions on audit() override / (re)compute region_results.
    if regions is not None:
        if last_residual_dict is None:
            raise ValueError(
                "audit(..., regions=...) requires last_residual_dict to build per-region tables"
            )
        from moju import __version__ as _moju_version
        from moju.monitor.implied_scoring import resolve_implied_scoring_options
        from moju.monitor.regions import (
            DEFAULT_REGION_MIN_POINTS,
            compute_region_results,
            normalize_regions,
            validate_region_min_points,
        )

        _opts = resolve_implied_scoring_options(
            constants=constants if constants is not None else (log[-1].get("constants") or {}),
            engine_defaults={
                "implied_metric": (log[-1].get("implied_scoring_settings") or {}).get(
                    "implied_metric"
                ),
                "implied_percentile": (log[-1].get("implied_scoring_settings") or {}).get(
                    "implied_percentile"
                ),
                "implied_noise_normalization": (log[-1].get("implied_scoring_settings") or {}).get(
                    "implied_noise_normalization"
                ),
            },
            implied_metric=implied_metric,
            implied_percentile=implied_percentile,
            implied_noise_normalization=implied_noise_normalization,
        )
        ref_shape = None
        for _content in (
            list((last_residual_dict.get("laws") or {}).values())
            + list((last_residual_dict.get("constitutive") or {}).values())
        ):
            a = jnp.asarray(_content)
            if a.size > 0:
                if a.ndim >= 2 and a.shape[-1] in (2, 3):
                    ref_shape = a.shape[:-1]
                else:
                    ref_shape = a.shape
                break
        normalized = normalize_regions(
            regions,
            reference_shape=ref_shape,
            region_names=region_names,
        )
        eff_rmin = (
            validate_region_min_points(region_min_points)
            if region_min_points is not None
            else DEFAULT_REGION_MIN_POINTS
        )
        # Prefer an existing engine-stored floor when per-call omits region_min_points.
        if region_min_points is None:
            prev = (log[-1].get("region_results") or {}).get("provenance") or {}
            if "region_min_points" in prev:
                eff_rmin = int(prev["region_min_points"])
            else:
                ms_r = ((log[-1].get("monitor_settings") or {}).get("regions") or {})
                if "region_min_points" in ms_r:
                    eff_rmin = int(ms_r["region_min_points"])
        region_block = compute_region_results(
            residual_dict=last_residual_dict,
            entry=log[-1],
            normalized_regions=normalized,
            region_min_points=eff_rmin,
            implied_scoring_opts=_opts,
            moju_version=_moju_version,
        )
        log[-1]["region_results"] = region_block
        ms = dict(log[-1].get("monitor_settings") or {})
        ms["regions"] = region_block.get("provenance")
        log[-1]["monitor_settings"] = ms

    step_metrics = _compute_log_step_metrics(log, r_ref)
    last_report_per_key: Dict[str, Any] = {}
    for entry, m in zip(log, step_metrics):
        entry["r_norm"] = m["r_norm"]
        entry["admissibility_score"] = m["admissibility_score"]
        entry["category_admissibility_score"] = m["category_admissibility_score"]
        entry["overall_admissibility_score"] = m["overall_admissibility_score"]
        last_report_per_key = dict(m["per_key_report"])
    overall = log[-1].get("overall_admissibility_score", 0.0) if log else 0.0
    report = {
        **_report_header(),
        "per_key": last_report_per_key,
        "per_category": log[-1].get("category_admissibility_score", {}) if log else {},
        "overall_admissibility_score": overall,
        "overall_admissibility_level": admissibility_level(overall),
        "monitor_run_mode": (log[-1].get("run_mode") if log else None),
        "implied_scoring_settings": dict(log[-1]["implied_scoring_settings"]),
    }
    if log and log[-1].get("conservation_budgets"):
        budgets = list(log[-1]["conservation_budgets"])
        for b in budgets:
            rk = b.get("residual_key")
            rep = (last_report_per_key or {}).get(rk) if rk else None
            if isinstance(rep, dict):
                b["r_norm"] = rep.get("r_norm")
                b["score"] = rep.get("admissibility_score")
                b["admissibility_level"] = rep.get("admissibility_level")
        report["conservation_budgets"] = budgets
        log[-1]["conservation_budgets"] = budgets
        cons_types = sorted(
            {str(b.get("failure_type")) for b in budgets if b.get("failure_type")}
        )
        prev = list(report.get("failure_types") or [])
        report["failure_types"] = sorted(set(prev) | set(cons_types))
    if log and log[-1].get("oscillator_reports"):
        report["oscillator_reports"] = list(log[-1]["oscillator_reports"])
    if log and log[-1].get("force_field_reports"):
        report["force_field_reports"] = list(log[-1]["force_field_reports"])
    if log and log[-1].get("interface_energy_reports"):
        report["interface_energy_reports"] = list(log[-1]["interface_energy_reports"])
    if log and log[-1].get("violation_locations"):
        from moju.monitor.boundary_ic import enrich_violation_locations

        locs = enrich_violation_locations(
            log[-1]["violation_locations"], last_report_per_key
        )
        report["violation_locations"] = locs
        log[-1]["violation_locations"] = locs
        ftypes = sorted(
            {
                str(loc.get("failure_type"))
                for loc in locs
                if loc.get("failure_type")
                and (
                    (loc.get("admissibility_level") not in (None, "High Admissibility"))
                    or (
                        loc.get("score") is not None
                        and float(loc["score"]) < float(ADM_HIGH_THRESHOLD)
                    )
                )
            }
        )
        all_types = sorted(
            {str(loc.get("failure_type")) for loc in locs if loc.get("failure_type")}
        )
        prev = list(report.get("failure_types") or [])
        report["failure_types"] = sorted(set(prev) | set(ftypes if ftypes else all_types))
    if log[-1].get("derivative_provenance"):
        report["derivative_provenance"] = dict(log[-1]["derivative_provenance"])
    if log[-1].get("law_sources"):
        report["law_sources"] = dict(log[-1]["law_sources"])
    if log[-1].get("implied_identifiability"):
        report["implied_identifiability"] = dict(log[-1]["implied_identifiability"])
    if log[-1].get("implied_scoring"):
        report["implied_scoring"] = dict(log[-1]["implied_scoring"])
    if log[-1].get("coarse_grid_warning"):
        report["coarse_grid_warning"] = dict(log[-1]["coarse_grid_warning"])
    elif last_residual_dict is not None:
        # Pull first available coarse-grid warning from closure_debug (estimates on).
        cd = last_residual_dict.get("closure_debug") or {}
        if isinstance(cd, dict):
            for _bn, _dbg in cd.items():
                if isinstance(_dbg, dict) and isinstance(_dbg.get("coarse_grid_warning"), dict):
                    report["coarse_grid_warning"] = dict(_dbg["coarse_grid_warning"])
                    break
    if log[-1].get("region_results"):
        report["region_results"] = log[-1]["region_results"]

    # Global percentile adequacy (same arithmetic as per-region flags).
    if log[-1].get("percentile_adequacy"):
        report["percentile_adequacy"] = dict(log[-1]["percentile_adequacy"])
    else:
        _iss = report.get("implied_scoring_settings") or {}
        if str(_iss.get("implied_metric", "")) == "percentile":
            from moju.monitor.regions import percentile_tail_adequacy

            _pct = float(_iss.get("implied_percentile", 95.0))
            n_global = None
            if last_residual_dict is not None:
                for _cat in ("laws", "constitutive"):
                    for _arr in (last_residual_dict.get(_cat) or {}).values():
                        a = jnp.asarray(_arr)
                        if a.size == 0:
                            continue
                        if a.ndim >= 2 and a.shape[-1] in (2, 3):
                            n_global = int(math.prod(a.shape[:-1]))
                        else:
                            n_global = int(a.size)
                        break
                    if n_global is not None:
                        break
            if n_global is None:
                rr = report.get("region_results") or {}
                prov = rr.get("provenance") or {}
                if prov.get("n_total") is not None:
                    n_global = int(prov["n_total"])
            if n_global is not None:
                pa = percentile_tail_adequacy(n_global, _pct)
                report["percentile_adequacy"] = pa
                log[-1]["percentile_adequacy"] = pa
    for opt_key in (
        "term_breakdown",
        "derivative_metadata",
        "derivative_provenance_ext",
        "derivative_error",
        "eval_mask",
        "diagnostic_warnings",
    ):
        if log[-1].get(opt_key) is not None:
            report[opt_key] = log[-1][opt_key]
    from moju.monitor.constitutive_closure_summary import build_constitutive_closure_summary

    report["constitutive_closure_summary"] = build_constitutive_closure_summary(last_report_per_key)

    from moju.monitor.audit_meta import audit_meta

    report["audit_meta"] = audit_meta(log, r_ref=r_ref)

    _apply_evaluation_coverage_policy(
        report,
        log[-1],
        policy=nonfinite_policy,
        last_residual_dict=last_residual_dict,
        eval_mask_label=eval_mask_label,
    )
    # Keep log entry aligned with the returned report (strict may null scores).
    if log:
        log[-1]["overall_admissibility_score"] = report.get("overall_admissibility_score")
        log[-1]["overall_admissibility_level"] = report.get("overall_admissibility_level")
        if report.get("coverage_status") is not None:
            log[-1]["coverage_status"] = report.get("coverage_status")
        if report.get("nonfinite_policy") is not None:
            log[-1]["nonfinite_policy"] = report.get("nonfinite_policy")
        adm_map = log[-1].get("admissibility_score")
        if isinstance(adm_map, dict):
            for k, row in (report.get("per_key") or {}).items():
                if isinstance(row, dict) and row.get("admissibility_level") == "Incomplete":
                    adm_map[k] = None

    from moju.monitor.results_layers import attach_results_architecture

    attach_results_architecture(report, profile=profile)

    if export_dir:
        import zipfile
        from pathlib import Path
        session_name = datetime.datetime.now().strftime("audit_%Y%m%d_%H%M")
        session_dir = Path(export_dir) / session_name
        session_dir.mkdir(parents=True, exist_ok=True)
        try:
            from moju.monitor.report import write_audit_pdf, write_residuals_json
            pdf_path = session_dir / "report.pdf"
            write_audit_pdf(report, str(pdf_path), model_name=model_name, model_id=model_id)
            if save_residuals and last_residual_dict is not None:
                json_path = session_dir / "residuals.json"
                write_residuals_json(last_residual_dict, str(json_path))
            zip_path = Path(export_dir) / f"{session_name}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in session_dir.iterdir():
                    zf.write(f, f"{session_name}/{f.name}")
        except ImportError as e:
            raise ImportError(
                "PDF export requires reportlab. Install with: pip install moju or pip install reportlab"
            ) from e

    return report


def _keys_by_category(plot_keys: Sequence[str]) -> Dict[str, List[str]]:
    order = ("laws", "constitutive", "scaling", "data")
    buckets: Dict[str, List[str]] = {c: [] for c in order}
    for k in plot_keys:
        if "/" not in k:
            continue
        p = k.split("/", 1)[0]
        if p in buckets:
            buckets[p].append(k)
    return buckets


def _parse_spatial_values_panel(panel: Mapping[str, Any], *, law_style: bool) -> Optional[Dict[str, Any]]:
    """
    Parse spatial law or constitutive panel with 1D, 2D, or 3D ``values`` arrays.

    **1D:** ``x`` (length ``nx``) and each ``values[k]`` shape ``(nx,)``. Output includes
    ``kind="1d"``, ``Z`` with shape ``(n_keys, nx)``.

    **2D:** ``x`` (``nx``), ``y`` (``ny``), each ``values[k]`` shape ``(ny, nx)`` with
    entry ``[j, i]`` at ``y[j], x[i]``. Output: ``kind="2d"``, ``Z`` ``(n_keys, ny, nx)``.

    **3D:** ``x``, ``y``, ``z`` 1D and each ``values[k]`` shape ``(nx, ny, nz)`` with
    ``[i, j, k]`` at ``x[i], y[j], z[k]``. Output: ``kind="3d"``, ``V`` ``(n_keys, nx, ny, nz)``.

    Optional ``log_step_index`` (int) is copied through for captions.
    Optional ``position_axis`` is kept for 1D (horizontal axis label hint).
    """
    values = panel.get("values")
    if values is None or not isinstance(values, Mapping):
        return None
    import numpy as np

    keys_sorted = sorted(values.keys())
    if not keys_sorted:
        return None
    arrs = [np.asarray(values[k], dtype=float) for k in keys_sorted]
    if not arrs:
        return None
    s0 = arrs[0].shape
    if not all(a.shape == s0 and a.ndim == arrs[0].ndim for a in arrs):
        return None
    nd = arrs[0].ndim

    log_step_index = panel.get("log_step_index")
    if log_step_index is not None and not isinstance(log_step_index, int):
        log_step_index = None

    def _labels() -> List[str]:
        lab: List[str] = []
        for k in keys_sorted:
            lk = str(k)
            if law_style:
                flat = lk if lk.startswith("laws/") else f"laws/{lk}"
                lab.append(pretty_residual_key(flat))
            else:
                lab.append(pretty_residual_key(lk))
        return lab

    labels = _labels()
    extra: Dict[str, Any] = {"row_labels": labels}
    if log_step_index is not None:
        extra["log_step_index"] = int(log_step_index)

    if nd == 1:
        if panel.get("y") is not None or panel.get("z") is not None:
            return None
        x = panel.get("x")
        if x is None:
            return None
        x_arr = np.asarray(x, dtype=float).ravel()
        if x_arr.size != s0[0]:
            return None
        out: Dict[str, Any] = {
            "kind": "1d",
            "x": x_arr,
            "Z": np.stack(arrs, axis=0),
            **extra,
        }
        pos_ax = panel.get("position_axis")
        if pos_ax is not None and str(pos_ax).strip():
            out["position_axis"] = str(pos_ax).strip()
        return out

    if nd == 2:
        if panel.get("z") is not None:
            return None
        x = panel.get("x")
        y = panel.get("y")
        if x is None or y is None:
            return None
        x_arr = np.asarray(x, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        ny, nx = s0
        if ny != y_arr.size or nx != x_arr.size:
            return None
        return {
            "kind": "2d",
            "x": x_arr,
            "y": y_arr,
            "Z": np.stack(arrs, axis=0),
            **extra,
        }

    if nd == 3:
        x = panel.get("x")
        y = panel.get("y")
        z = panel.get("z")
        if x is None or y is None or z is None:
            return None
        x_arr = np.asarray(x, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        z_arr = np.asarray(z, dtype=float).ravel()
        nx, ny, nz = s0
        if nx != x_arr.size or ny != y_arr.size or nz != z_arr.size:
            return None
        return {
            "kind": "3d",
            "x": x_arr,
            "y": y_arr,
            "z": z_arr,
            "V": np.stack(arrs, axis=0),
            **extra,
        }

    return None


def _parse_spatial_law_panel(spatial_law_panel: Optional[Any]) -> Optional[Dict[str, Any]]:
    """See :func:`_parse_spatial_values_panel` (``law_style=True``)."""
    if spatial_law_panel is None:
        return None
    if not isinstance(spatial_law_panel, Mapping):
        return None
    return _parse_spatial_values_panel(spatial_law_panel, law_style=True)


def _parse_spatial_rnorm_panel(spatial_rnorm_panel: Optional[Any]) -> Optional[Dict[str, Any]]:
    """See :func:`_parse_spatial_values_panel` (``law_style=False``)."""
    if spatial_rnorm_panel is None:
        return None
    if not isinstance(spatial_rnorm_panel, Mapping):
        return None
    return _parse_spatial_values_panel(spatial_rnorm_panel, law_style=False)


def _worst_keys_table_rows(
    log: List[Dict[str, Any]],
    plot_keys: List[str],
    metrics: List[Dict[str, Any]],
    *,
    top_n: int = 12,
) -> List[Dict[str, Any]]:
    """Final-step per-key rows sorted by R_norm descending (for troubleshooting table).

    ``Not identifiable`` implied rows are appended after scored keys so they remain
    visible in the Plotly / export listing (they are never treated as passing).
    """
    if not log or not metrics:
        return []
    from moju.monitor.visualize_labels import pretty_residual_key

    last_entry = log[-1]
    scale_map = last_entry.get("scale") or {}
    per = metrics[-1].get("per_key_report") or {}
    rows: List[Dict[str, Any]] = []
    not_ident_rows: List[Dict[str, Any]] = []
    for k in plot_keys:
        rep = per.get(k)
        if not isinstance(rep, Mapping):
            continue
        level = str(rep.get("admissibility_level") or "")
        is_ni = level == "Not identifiable" or rep.get("identifiability_status") == "not_identifiable"
        is_incomplete = level == "Incomplete" or rep.get("coverage_incomplete") is True
        try:
            rn_f = float(rep.get("r_norm"))
        except (TypeError, ValueError):
            rn_f = float("nan")
        if not is_ni and not is_incomplete and not math.isfinite(rn_f):
            continue
        try:
            r_eff = float(rep.get("rms"))
        except (TypeError, ValueError):
            r_eff = float("nan")
        sk_raw = scale_map.get(k)
        try:
            sk_f = float(sk_raw) if sk_raw is not None else float("nan")
        except (TypeError, ValueError):
            sk_f = float("nan")
        if not math.isfinite(sk_f) or sk_f <= 0:
            if math.isfinite(r_eff) and math.isfinite(rn_f) and rn_f != 0.0:
                sk_f = abs(r_eff / rn_f)
            else:
                sk_f = float("nan")
        try:
            adm_raw = rep.get("admissibility_score")
            adm_f = float(adm_raw) if adm_raw is not None else float("nan")
        except (TypeError, ValueError):
            adm_f = float("nan")
        prefix = k.split("/", 1)[0] if "/" in str(k) else "other"
        row: Dict[str, Any] = {
            "key": k,
            "display": pretty_residual_key(str(k)),
            "r_eff": r_eff,
            "scale_k": sk_f,
            "r_norm": rn_f,
            "admissibility": adm_f if math.isfinite(adm_f) else None,
            "admissibility_score": adm_f if math.isfinite(adm_f) else None,
            "admissibility_level": level or admissibility_level(adm_f if math.isfinite(adm_f) else None),
            "category": prefix,
        }
        if rep.get("implied_metric") is not None:
            row["implied_metric"] = rep.get("implied_metric")
            row["implied_percentile"] = rep.get("implied_percentile")
            row["implied_noise_normalization"] = rep.get("implied_noise_normalization")
            row["admissibility_metric"] = rep.get("admissibility_metric")
            if rep.get("r_max_raw") is not None:
                row["r_max_raw"] = rep.get("r_max_raw")
        if is_ni:
            row["admissibility_level"] = "Not identifiable"
            # Missing score → null in JSON (never NaN / 0.0).
            row["admissibility"] = None
            row["admissibility_score"] = None
            if rep.get("excluded_fraction") is not None:
                row["excluded_fraction"] = rep.get("excluded_fraction")
            if rep.get("identifiability_reason"):
                row["identifiability_reason"] = rep.get("identifiability_reason")
            not_ident_rows.append(row)
        elif is_incomplete:
            row["admissibility_level"] = "Incomplete"
            row["admissibility"] = None
            row["admissibility_score"] = None
            rows.append(row)
        else:
            rows.append(row)
    rows.sort(key=lambda r: r["r_norm"], reverse=True)
    cap = max(1, int(top_n))
    # Keep scored worst keys first; always surface Not identifiable rows within the cap.
    scored = rows[: max(0, cap - len(not_ident_rows))]
    return scored + not_ident_rows[:cap]


def _build_visualize_bundle(
    log: List[Dict[str, Any]],
    keys: Optional[List[str]],
    r_ref: Optional[Dict[str, float]],
    max_legend_keys: int,
    *,
    spatial_parsed: Optional[Dict[str, Any]],
    spatial_rnorm_parsed: Optional[Dict[str, Any]] = None,
    mode: str,
    worst_keys_top_n: int = 12,
    closure_debug: Optional[Dict[str, Dict[str, Any]]] = None,
    residuals: Optional[Dict[str, Any]] = None,
    spatial_coord_hint: Optional[str] = None,
    state_field_snapshots: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Shared arrays and metadata for :func:`visualize` (Plotly).

    Does not mutate ``log``. Requires ``numpy`` (already a moju dependency).
    """
    import numpy as np

    if not log:
        return None
    first_rms = log[0].get("rms", {})
    plot_keys = list(keys) if keys is not None else list(first_rms.keys())
    if not plot_keys:
        return None
    metrics = _compute_log_step_metrics(log, r_ref)
    n = len(log)
    indices = np.arange(n, dtype=float)
    cap = max(1, int(max_legend_keys))
    use_bar_chart = mode == "eval" or (mode == "training" and n == 1)
    bar_keys = plot_keys[: min(48, len(plot_keys))]

    buckets = _keys_by_category(plot_keys)
    category_training: Dict[str, Dict[str, Any]] = {}
    cat_order = ("laws", "constitutive")
    for cat in cat_order:
        cat_keys = sorted(buckets.get(cat, []))[:cap]
        nk = len(cat_keys)
        mat = np.zeros((nk, n)) if nk else np.zeros((0, n))
        reff_mat = np.zeros((nk, n)) if nk else np.zeros((0, n))
        for j in range(n):
            rms_j = (log[j].get("rms") or {}) if isinstance(log[j], dict) else {}
            for i, kk in enumerate(cat_keys):
                v = metrics[j]["r_norm"].get(kk)
                mat[i, j] = float(v) if v is not None else float("nan")
                rv = rms_j.get(kk)
                try:
                    rv_f = float(rv) if rv is not None else float("nan")
                except (TypeError, ValueError):
                    rv_f = float("nan")
                reff_mat[i, j] = rv_f
        category_training[cat] = {
            "keys": cat_keys,
            "displays": [pretty_residual_key(k) for k in cat_keys],
            "r_norm_mat": mat,
            "r_eff_mat": reff_mat,
        }

    legend_keys = plot_keys[: min(cap, len(plot_keys))]
    r_norm_mat = np.zeros((len(legend_keys), n))
    for j in range(n):
        for i, kk in enumerate(legend_keys):
            v = metrics[j]["r_norm"].get(kk)
            r_norm_mat[i, j] = float(v) if v is not None else float("nan")

    legend_display = [pretty_residual_key(k) for k in legend_keys]
    bar_display = [pretty_residual_key(k) for k in bar_keys]
    bar_values = []
    bar_values_eff: List[float] = []
    last_rn = metrics[-1]["r_norm"]
    last_rms = (log[-1].get("rms") or {}) if isinstance(log[-1], dict) else {}
    for kk in bar_keys:
        v = last_rn.get(kk)
        bar_values.append(float(v) if v is not None else float("nan"))
        rv = last_rms.get(kk)
        try:
            bar_values_eff.append(float(rv) if rv is not None else float("nan"))
        except (TypeError, ValueError):
            bar_values_eff.append(float("nan"))
    bar_values_arr = np.asarray(bar_values, dtype=float)
    bar_values_eff_arr = np.asarray(bar_values_eff, dtype=float)

    cat_colors = {
        "laws": "#4e79a7",
        "constitutive": "#f28e2b",
        "scaling": "#59a14f",
        "data": "#b07aa1",
    }
    last_cat = metrics[-1]["category_admissibility_score"]
    cats_fin = [
        (pretty_category_name(c), float(last_cat[c]))
        for c in cat_colors
        if c in last_cat and np.isfinite(last_cat[c])
    ]
    nr_title = "Normalized Residuals"
    if not use_bar_chart and len(plot_keys) > len(legend_keys):
        nr_title = f"Normalized Residuals (showing {len(legend_keys)} of {len(plot_keys)} keys)"

    category_titles = {
        "laws": "Governing Laws Residuals (R_eff)",
        "constitutive": "Constitutive Residuals (R_eff)",
        "scaling": "Scaling Residuals (R_eff)",
    }

    return {
        "log": log,
        "metrics": metrics,
        "n": n,
        "indices": indices,
        "plot_keys": plot_keys,
        "legend_keys": legend_keys,
        "legend_display": legend_display,
        "r_norm_mat": r_norm_mat,
        "category_training": category_training,
        "category_titles": category_titles,
        "use_bar_chart": use_bar_chart,
        "bar_keys": bar_keys,
        "bar_display": bar_display,
        "bar_values": bar_values_arr,
        "bar_values_eff": bar_values_eff_arr,
        "overall_adm": [
            (
                float(metrics[i]["overall_admissibility_score"])
                if metrics[i].get("overall_admissibility_score") is not None
                else float("nan")
            )
            for i in range(n)
        ],
        "cats_fin": cats_fin,
        "cat_colors": cat_colors,
        "spatial": spatial_parsed,
        "spatial_rnorm": spatial_rnorm_parsed,
        "mode": mode,
        "nr_title": nr_title,
        "np": np,
        "worst_keys_rows": _worst_keys_table_rows(
            log, plot_keys, metrics, top_n=worst_keys_top_n
        ),
        "monitor_run_mode": log[-1].get("run_mode"),
        "closure_debug": dict(closure_debug) if closure_debug else None,
        "residuals": residuals,
        "spatial_coord_hint": spatial_coord_hint,
        "state_field_snapshots": list(state_field_snapshots) if state_field_snapshots else None,
    }


def _extract_state_field_snapshots(
    state_pred: Optional[Mapping[str, Any]],
    spatial: Optional[Dict[str, Any]],
    *,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """
    Up to ``limit`` plottable slices from ``state_pred`` aligned to the parsed law spatial bundle.

    Skips coordinate keys ``x`` / ``y`` / ``z`` / ``t``. Supports ``spatial`` panels with
    ``kind`` ``1d`` (line) or ``2d`` (heatmap); other shapes yield an empty list.
    """
    if not state_pred or limit <= 0:
        return []
    import numpy as np

    skip = frozenset({"x", "y", "z", "t"})
    candidates = sorted(k for k in state_pred.keys() if str(k) not in skip)

    def _arr(val: Any) -> Optional[np.ndarray]:
        try:
            return np.asarray(jnp.asarray(val), dtype=float)
        except (TypeError, ValueError):
            return None

    out: List[Dict[str, Any]] = []
    if not isinstance(spatial, dict):
        return out
    kind = spatial.get("kind")
    if kind == "1d":
        xv = spatial.get("x")
        if xv is None:
            return out
        xs = np.asarray(xv, dtype=float).ravel()
        nx = int(xs.size)
        if nx == 0:
            return out
        for k in candidates:
            arr = _arr(state_pred.get(k))
            if arr is None:
                continue
            a = arr.ravel() if arr.ndim <= 1 else None
            if a is None or a.shape[0] != nx:
                continue
            out.append({"name": str(k), "kind": "1d", "x": xs.copy(), "z": np.asarray(a, dtype=float)})
            if len(out) >= limit:
                break
        return out
    if kind == "2d":
        xa_raw = spatial.get("x")
        ya_raw = spatial.get("y")
        if xa_raw is None or ya_raw is None:
            return out
        xv = np.asarray(xa_raw, dtype=float).ravel()
        yv = np.asarray(ya_raw, dtype=float).ravel()
        ny_ok, nx_ok = int(yv.size), int(xv.size)
        if ny_ok == 0 or nx_ok == 0:
            return out
        for k in candidates:
            arr = _arr(state_pred.get(k))
            if arr is None or arr.ndim != 2:
                continue
            if arr.shape != (ny_ok, nx_ok):
                continue
            out.append(
                {
                    "name": str(k),
                    "kind": "2d",
                    "x": xv.copy(),
                    "y": yv.copy(),
                    "z": np.asarray(arr, dtype=float),
                }
            )
            if len(out) >= limit:
                break
        return out
    return out


def _maybe_build_spatial_panels(
    log_full: List[Dict[str, Any]],
    spatial_law_panel: Optional[Dict[str, Any]],
    spatial_rnorm_panel: Optional[Dict[str, Any]],
    residuals: Optional[Dict[str, Any]],
    state_pred: Optional[Mapping[str, Any]],
    r_ref: Optional[Dict[str, float]],
    spatial_coord_key: str,
    spatial_prefer_last_t: bool,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if residuals is None:
        return spatial_law_panel, spatial_rnorm_panel

    pred: Dict[str, Any] = {}
    if state_pred is not None:
        pred.update(dict(state_pred))
    if log_full:
        snap = log_full[-1].get("coord_snapshot")
        if isinstance(snap, Mapping):
            for k in ("x", "y", "z", "t"):
                if k in snap and snap[k] is not None and k not in pred:
                    pred[k] = snap[k]

    log_entry = log_full[-1] if log_full else None
    first_rms = (log_full[0].get("rms") or {}) if log_full else {}
    log_step_index = len(log_full) - 1 if log_full else None
    rr = dict(r_ref) if r_ref else {}
    auto_law, auto_rnorm = build_spatial_rnorm_panels_from_residuals(
        residuals,
        pred,
        coord_key=str(spatial_coord_key),
        prefer_last_t=bool(spatial_prefer_last_t),
        log_entry=log_entry,
        first_rms=first_rms,
        r_ref=rr,
        log_step_index=log_step_index,
    )

    law_out = spatial_law_panel if spatial_law_panel is not None else auto_law
    rnorm_out = spatial_rnorm_panel if spatial_rnorm_panel is not None else auto_rnorm
    return law_out, rnorm_out


def build_monitor_visualize_bundle(
    log: List[Dict[str, Any]],
    keys: Optional[List[str]] = None,
    r_ref: Optional[Dict[str, float]] = None,
    max_legend_keys: int = 16,
    *,
    spatial_law_panel: Optional[Dict[str, Any]] = None,
    spatial_rnorm_panel: Optional[Dict[str, Any]] = None,
    mode: str = "training",
    residuals: Optional[Dict[str, Any]] = None,
    state_pred: Optional[Mapping[str, Any]] = None,
    spatial_coord_key: str = "x",
    spatial_prefer_last_t: bool = True,
    engine: Optional[Any] = None,
    worst_keys_top_n: int = 12,
    show_state_overlay: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Build the internal visualization bundle (same as :func:`visualize` uses for Plotly).

    Intended for Studio and other callers that want several small Plotly figures instead of
    one combined subplot grid.

    Spatial panels always show per-point ``|r|`` (the same per-point quantity whose RMS
    feeds ``R_eff``).

    ``engine``: when ``residuals`` is omitted, use :attr:`ResidualEngine.last_residuals` if given.

    ``mode``: same as :func:`visualize` — ``training`` or ``eval``; ``test`` is a silent alias for ``eval``.

    ``show_state_overlay``: when ``True``, optional predicted-state overlays are placed in the
    bundle for Plotly (same semantics as :func:`visualize`).
    """
    eff_residuals = residuals
    if eff_residuals is None and engine is not None:
        eff_residuals = getattr(engine, "last_residuals", None)
    closure_debug_sidecar: Optional[Dict[str, Dict[str, Any]]] = None
    if isinstance(eff_residuals, dict):
        cd = eff_residuals.get("closure_debug")
        if isinstance(cd, dict) and cd:
            closure_debug_sidecar = cd
    law_panel, rnorm_panel = _maybe_build_spatial_panels(
        log,
        spatial_law_panel,
        spatial_rnorm_panel,
        eff_residuals,
        state_pred,
        r_ref,
        spatial_coord_key,
        spatial_prefer_last_t,
    )
    mode = _normalize_visualize_mode(mode)
    work_log = list(log)
    if mode == "eval" and len(work_log) > 1:
        work_log = work_log[-1:]
    spatial_parsed = _parse_spatial_law_panel(law_panel)
    spatial_rnorm_parsed = _parse_spatial_rnorm_panel(rnorm_panel)
    state_snaps: Optional[List[Dict[str, Any]]] = None
    if bool(show_state_overlay) and state_pred is not None:
        state_snaps = _extract_state_field_snapshots(state_pred, spatial_parsed)
        if not state_snaps:
            state_snaps = None
    return _build_visualize_bundle(
        work_log,
        keys,
        r_ref,
        max_legend_keys,
        spatial_parsed=spatial_parsed,
        spatial_rnorm_parsed=spatial_rnorm_parsed,
        mode=mode,
        worst_keys_top_n=worst_keys_top_n,
        closure_debug=closure_debug_sidecar,
        residuals=eff_residuals,
        spatial_coord_hint=str(spatial_coord_key),
        state_field_snapshots=state_snaps,
    )


def visualize(
    log: List[Dict[str, Any]],
    keys: Optional[List[str]] = None,
    backend: str = "plotly",
    *,
    r_ref: Optional[Dict[str, float]] = None,
    max_legend_keys: int = 16,
    mode: str = "training",
    spatial_law_panel: Optional[Dict[str, Any]] = None,
    spatial_rnorm_panel: Optional[Dict[str, Any]] = None,
    residuals: Optional[Dict[str, Any]] = None,
    state_pred: Optional[Mapping[str, Any]] = None,
    spatial_coord_key: str = "x",
    spatial_prefer_last_t: bool = True,
    engine: Optional[Any] = None,
    figure_title: Optional[str] = None,
    step_label: str = "Step",
    r_norm_scale: str = "log",
    spatial_heatmap_colorscale: Optional[str] = None,
    dashboard_mode: str = "single-figure",
    theme: str = "light",
    baseline_score: Optional[float] = None,
    export_buttons: bool = True,
    show_branding: bool = False,
    visualize_layout: str = "single",
    worst_keys_top_n: int = 12,
    density: str = "comfortable",
    show_state_overlay: bool = False,
) -> Any:
    """
    Monitor dashboard from ``ResidualEngine`` log entries (``rms``, ``scale``).

    Uses the same R_norm / admissibility rules as :func:`audit` via
    :func:`_compute_log_step_metrics` and **does not mutate** ``log``.

    **Modes**

    - ``training`` (multi-step) — **Top row:** overall admissibility vs step (with final
      value marker) and **horizontal category admissibility bars** (laws / constitutive,
      final step). **Second row:** **two** KPI indicators (Governing, Constitutive) only.
      **Third row:** two panels — :math:`R_{\\mathrm{norm}}` vs
      step for **governing laws** and **constitutive** (``data/`` and ``scaling/`` omitted);
      **y-axis** is ``log10(R_{\\mathrm{eff}} + \\varepsilon)`` by default, or linear if
      ``r_norm_scale="linear"``. **Fourth row:** **vs spatial coordinate** (last logged step)
      for laws and constitutive: per-point :math:`|r|`, the same per-point quantity whose RMS
      feeds :math:`R_{\\mathrm{eff}}` (R_eff-aligned spatial heatmap). Placeholders if no
      spatial data. Pass ``spatial_*_panel``, or ``residuals`` with coordinates from
      ``state_pred``, or ``residuals`` with the **last** log entry's ``coord_snapshot``
      (written by :meth:`ResidualEngine.compute_residuals` when the built state has ``x`` /
      ``y`` / ``z`` / ``t``).
    - ``training`` (single log entry) — horizontal bars for normalized residuals, category
      admissibility bars, spatial row (|residual| vs position by default).
    - ``eval`` — Uses the **last** log entry for scalar metrics; **no vs-step admissibility
      panel** (category breakdown is **full width** on its row). **Second row:** **three**
      KPI indicators (Governing, Constitutive, Scaling; **no** Data KPI card—``data/`` remains
      in breakdown and per-key views). **Spatial row** shows |residual| vs position by default
      (same log/linear display scale as training for heatmaps), plus horizontal bar chart of
      normalized residuals and category admissibility. The legacy value ``mode="test"`` is
      accepted and treated like ``eval``.

    **Spatial panel**

    The log stores **scalar** RMS per key per step only. Pass panels built from the
    **last** ``compute_residuals`` / final log step (callers may set optional
    ``log_step_index`` on the dict for captions).

    **1D:** ``x`` (length ``nx``) and ``values`` with 1D arrays ``(nx,)``. Law keys may be
    bare names or ``laws/<name>``. Optional ``position_axis`` sets the horizontal axis
    label (default ``x``).

    **2D:** ``x``, ``y`` 1D and each ``values[k]`` with shape ``(len(y), len(x))``.

    **3D:** ``x``, ``y``, ``z`` 1D and each ``values[k]`` with shape
    ``(len(x), len(y), len(z))``.

    For constitutive-only slices use ``spatial_rnorm_panel`` (flat keys). **Plotly**
    renders 1D/2D/3D spatial panels.

    **Backends**

    - ``plotly`` (default) — interactive figure (included in core ``moju``).
    - ``none`` — returns ``None``.

    ``backend="matplotlib"`` is **not supported** (raises ``ValueError``); use ``plotly``.

    Parameters
    ----------
    log
        Entries from ``ResidualEngine.log`` (after ``compute_residuals``).
    keys
        Subset of flat residual keys to plot; default = all keys in the first entry.
    backend
        ``plotly`` (default) or ``none``.
    r_ref
        Optional per-key reference scale overrides (same as :func:`audit`).
    max_legend_keys
        Cap legend entries on per-key line plots for readability (training mode, multi-step).
    mode
        ``training`` or ``eval``. Eval mode slices to the last entry when ``len(log) > 1``.
        ``test`` is accepted as a silent alias for ``eval``.
    spatial_law_panel
        Optional ``dict`` with ``x`` and ``values`` (see above).
    spatial_rnorm_panel
        Optional ``dict`` with ``x`` and ``values`` for per-key R_norm spatial slices.
    residuals
        Optional nested residual dict (same shape as ``compute_residuals`` output). When
        both ``spatial_law_panel`` and ``spatial_rnorm_panel`` are omitted, panels are built
        for the **last** log step from ``state_pred`` coordinates and/or the last entry's
        ``coord_snapshot`` (lists of floats), merged so snapshot fills only missing axes.
        If coordinates are still missing but law/constitutive arrays share a consistent 1D
        length, a neutral ``linspace(0, 1, n)`` axis is inferred so ``residuals=`` alone can
        suffice (e.g. ``visualize(log, mode=\"eval\", residuals=...)``).
    state_pred
        Optional state dict with coordinate arrays (``x``, optional ``y`` / ``z``, ``t``) for
        auto spatial panels. May be omitted or partial when ``log[-1]["coord_snapshot"]``
        supplies the missing axes.
    spatial_coord_key
        Primary 1D axis name when falling back from 3D/2D to a line slice (default ``"x"``).
    spatial_prefer_last_t
        If True and ``t`` is present, use the last time slice of residual fields.
    show_state_overlay
        When ``True``, try to add an optional **predicted-state** overlay row aligned to law
        spatial axes (requires ``state_pred`` and compatible field layouts). Default ``False``.
    engine
        Optional :class:`ResidualEngine` whose :attr:`~ResidualEngine.last_residuals` is used
        when ``residuals`` is omitted, so ``visualize(engine.log, engine=engine)`` can build
        spatial heatmaps using log ``coord_snapshot`` (same convenience as Moju Studio).
    figure_title
        Optional override for the Plotly figure layout title. If omitted or blank, a mode-specific
        default is used (training vs eval). The single-figure dashboard shows this as the report
        header (training default: :data:`DEFAULT_VISUALIZE_TITLE_TRAINING`;
        eval default: :data:`DEFAULT_VISUALIZE_TITLE_EVAL`).
    step_label
        X-axis label for training step axis (e.g. ``Iteration`` or ``Epoch``).
    r_norm_scale
        ``log`` (default) plots ``log10(R_norm + ε)`` on the three category residual
        panels; ``linear`` plots raw ``R_norm``. Does not affect the overall admissibility
        axis.
    spatial_heatmap_colorscale
        Plotly colorscale name for optional spatial heatmaps (e.g. ``\"Viridis\"``, ``\"Cividis\"``).
        Default ``None`` uses ``Viridis`` in the Plotly backend.
    show_branding
        If True, show the Moju forensic-suite watermark on the main dashboard. Default False.
    visualize_layout
        ``\"single\"`` (default) returns one Plotly figure (or dash-tabs payload). ``\"split\"``
        also includes a separate ``worst_keys`` table figure: for ``single-figure`` the return value
        is ``{\"monitor\": fig, \"worst_keys\": table_fig}``; for ``dash-tabs`` the payload dict
        gains a ``\"worst_keys\"`` entry.
    worst_keys_top_n
        Number of rows in the worst-keys table (final step, sorted by ``R_norm``).
    density
        ``\"comfortable\"`` (default) or ``\"compact\"`` — slightly tighter typography on the main figure.
    theme
        Must be ``\"light\"`` (default). Plotly monitor figures use a single light enterprise style;
        ``\"dark\"`` is not supported.

    Returns
    -------
    Depends on ``backend``, ``dashboard_mode``, and ``visualize_layout``:

    - ``backend=\"plotly\"``, ``dashboard_mode=\"single-figure\"``, ``visualize_layout=\"single\"``:
      one Plotly :class:`plotly.graph_objects.Figure` (training or eval monitor layout).
    - ``backend=\"plotly\"``, ``dashboard_mode=\"dash-tabs\"``: a ``dict`` with at least
      ``{\"mode\": \"dash-tabs\", \"tabs\": {...}}`` mapping tab ids to figures (and optional
      metadata). Keys under ``tabs`` always include ``kpi``, ``admissibility``, ``forensic_heatmaps``,
      ``convergence``; when ``closure_debug`` is present, ``constitutive_divergence`` is included;
      when non-empty predicted-state snapshots were built from ``show_state_overlay`` and ``state_pred``,
      ``state_snapshot`` is included too.
    - ``visualize_layout=\"split\"``: a ``dict`` with ``\"monitor\"`` (figure or dash-tabs payload)
      and ``\"worst_keys\"`` (a separate Plotly table figure). When ``dashboard_mode=\"dash-tabs\"``,
      ``monitor`` is the dash-tabs dict and it also receives a top-level ``\"worst_keys\"`` entry
      (same table figure).
    - ``backend=\"none\"``: ``None``.
    """
    if backend == "none":
        return None
    if backend == "matplotlib":
        raise ValueError(
            'visualize(..., backend="matplotlib") is no longer supported; '
            'use backend="plotly" (default); Plotly is included in pip install moju.'
        )
    if backend != "plotly":
        raise ValueError(f"Unknown visualize backend {backend!r}; use 'plotly' or 'none'.")
    mode = _normalize_visualize_mode(mode)
    if mode not in ("training", "eval"):
        raise ValueError("mode must be 'training' or 'eval' (or 'test' as an alias for 'eval')")
    if r_norm_scale not in ("log", "linear"):
        raise ValueError("r_norm_scale must be 'log' or 'linear'")
    if dashboard_mode not in ("single-figure", "dash-tabs"):
        raise ValueError("dashboard_mode must be 'single-figure' or 'dash-tabs'")
    if visualize_layout not in ("single", "split"):
        raise ValueError("visualize_layout must be 'single' or 'split'")
    if density not in ("comfortable", "compact"):
        raise ValueError("density must be 'comfortable' or 'compact'")
    if theme != "light":
        raise ValueError("visualize Plotly styling supports theme='light' only; dark mode is no longer supported.")

    eff_residuals = residuals
    if eff_residuals is None and engine is not None:
        eff_residuals = getattr(engine, "last_residuals", None)
    closure_debug_sidecar: Optional[Dict[str, Dict[str, Any]]] = None
    if isinstance(eff_residuals, dict):
        cd = eff_residuals.get("closure_debug")
        if isinstance(cd, dict) and cd:
            closure_debug_sidecar = cd

    law_panel, rnorm_panel = _maybe_build_spatial_panels(
        log,
        spatial_law_panel,
        spatial_rnorm_panel,
        eff_residuals,
        state_pred,
        r_ref,
        spatial_coord_key,
        spatial_prefer_last_t,
    )

    work_log = list(log)
    if mode == "eval" and len(work_log) > 1:
        work_log = work_log[-1:]

    spatial_parsed = _parse_spatial_law_panel(law_panel)
    spatial_rnorm_parsed = _parse_spatial_rnorm_panel(rnorm_panel)
    state_vis_snaps: Optional[List[Dict[str, Any]]] = None
    if bool(show_state_overlay) and state_pred is not None:
        state_vis_snaps = _extract_state_field_snapshots(state_pred, spatial_parsed)
        if not state_vis_snaps:
            state_vis_snaps = None
    bundle = _build_visualize_bundle(
        work_log,
        keys,
        r_ref,
        max_legend_keys,
        spatial_parsed=spatial_parsed,
        spatial_rnorm_parsed=spatial_rnorm_parsed,
        mode=mode,
        worst_keys_top_n=worst_keys_top_n,
        closure_debug=closure_debug_sidecar,
        residuals=eff_residuals,
        spatial_coord_hint=str(spatial_coord_key),
        state_field_snapshots=state_vis_snaps,
    )
    if bundle is None:
        return None

    resolved_title = _resolve_visualize_figure_title(mode, figure_title)

    try:
        from moju.monitor.visualize_plotly import (
            build_plotly_monitor_figure,
            build_worst_keys_table_figure,
        )

        out = build_plotly_monitor_figure(
            bundle,
            figure_title=resolved_title,
            step_label=step_label,
            r_norm_scale=r_norm_scale,
            spatial_heatmap_colorscale=spatial_heatmap_colorscale,
            dashboard_mode=dashboard_mode,
            theme=theme,
            baseline_score=baseline_score,
            export_buttons=export_buttons,
            show_branding=show_branding,
            density=density,
        )
        if visualize_layout == "split":
            wk = build_worst_keys_table_figure(bundle)
            if isinstance(out, dict):
                out = dict(out)
                out["worst_keys"] = wk
                return out
            return {"monitor": out, "worst_keys": wk}
        return out
    except ImportError:
        return None


def _coord_snapshot_from_merged(merged: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Extract 1D ``x`` / ``y`` / ``z`` / ``t`` vectors from built state for JSON-safe log storage.

    Used for :attr:`ResidualEngine.log` ``coord_snapshot`` so :func:`visualize` can build
    position heatmaps when ``state_pred`` is omitted but the last log step recorded coords.

    When ``x`` and ``t`` together form a flattened ``ij``-indexing meshgrid
    (``n_t`` blocks of ``n_x`` repeated x values), the unique axis vectors are stored as
    ``x_grid``, ``t_grid``, and ``grid_shape = [n_t, n_x]`` so visualization functions can
    reconstruct the 2-D layout.
    """
    import numpy as np

    out: Dict[str, Any] = {}
    for key in ("x", "y", "z", "t"):
        if key not in merged:
            continue
        raw = merged.get(key)
        if raw is None:
            continue
        try:
            arr = np.asarray(jax.device_get(jnp.asarray(raw)), dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        if arr.size == 0:
            continue
        out[key] = [float(v) for v in arr.tolist()]

    # Detect flattened ij-meshgrid structure over (t, x) and store unique grid axes.
    if "x" in out and "t" in out:
        x_raw = np.array(out["x"], dtype=float)
        t_raw = np.array(out["t"], dtype=float)
        n = x_raw.size
        if n == t_raw.size and n > 1:
            x_uniq = np.unique(x_raw)
            t_uniq = np.unique(t_raw)
            nx, nt = int(x_uniq.size), int(t_uniq.size)
            if nx > 1 and nt > 1 and nx * nt == n:
                try:
                    t_blk = t_raw.reshape(nt, nx)
                    x_blk = x_raw.reshape(nt, nx)
                    if np.allclose(t_blk, t_uniq[:, None]) and np.allclose(x_blk, x_uniq[None, :]):
                        out["x_grid"] = [float(v) for v in x_uniq.tolist()]
                        out["t_grid"] = [float(v) for v in t_uniq.tolist()]
                        out["grid_shape"] = [nt, nx]
                except (ValueError, TypeError):
                    pass

    return out


def _default_minimal_user_fns() -> Dict[str, Callable[..., Any]]:
    """
    Default helper closures for the minimal-input path.
    These are only used when the caller does not provide the same key in ``user_fns``.
    """
    return {
        "alpha": lambda k, rho, cp: jnp.asarray(k) / (jnp.asarray(rho) * jnp.asarray(cp)),
        "D": lambda fo_mass, t, L: jnp.asarray(fo_mass) * (jnp.asarray(L) ** 2) / jnp.asarray(t),
        "nu": lambda mu, rho: jnp.asarray(mu) / jnp.asarray(rho),
        "mu": lambda rho, nu: jnp.asarray(rho) * jnp.asarray(nu),
        "kappa": lambda u, L, pe: jnp.asarray(u) * jnp.asarray(L) / jnp.asarray(pe),
        "c": lambda omega, L, st_wave: jnp.asarray(omega) * jnp.asarray(L) / jnp.asarray(st_wave),
    }


def build_minimal_residual_engine(
    *,
    law_names: Sequence[str],
    constants: Optional[Dict[str, Any]] = None,
    groups: Optional[List[Dict[str, Any]]] = None,
    constitutive_audit: Optional[List[Dict[str, Any]]] = None,
    user_fns: Optional[Dict[str, Callable[..., Any]]] = None,
    derived_state_chain: Optional[List[Dict[str, Any]]] = None,
    state_builder: Optional[
        Callable[[Any, Any, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
    ] = None,
    primary_fields: Optional[List[str]] = None,
    law_implied_audits: bool = True,
    enable_omit_messages: bool = True,
    best_effort_partial: bool = True,
    coord_dimension: int = 1,
    law_scale_mode: str = "auto",
    state_units: str = "nondimensional",
    nondim_scales: Optional[NondimScales] = None,
    nondim_scales_overrides: Optional[Dict[str, Any]] = None,
) -> "ResidualEngine":
    """
    Build a law-first :class:`ResidualEngine` for minimal-input workflows.

    The engine auto-builds identity law specs from ``law_names`` and prepends implied
    groups for those laws. User-provided group specs override inferred groups by
    ``output_key``.
    """
    if coord_dimension not in (1, 2, 3):
        raise ValueError("coord_dimension must be one of {1, 2, 3}")
    law_names = [str(n) for n in (law_names or []) if str(n).strip()]
    if not law_names:
        raise ValueError("build_minimal_residual_engine requires at least one law name")
    laws = [build_law_spec_identity(n) for n in law_names]
    implied_groups = implied_group_specs_for_laws(law_names)
    merged_groups = merge_implied_groups_first(implied_groups, list(groups or []))
    eff_user_fns = dict(_default_minimal_user_fns())
    eff_user_fns.update(dict(user_fns or {}))
    return ResidualEngine(
        constants=constants,
        laws=laws,
        groups=merged_groups,
        constitutive_audit=constitutive_audit,
        derived_state_chain=derived_state_chain,
        state_builder=state_builder,
        user_fns=eff_user_fns,
        enable_omit_messages=enable_omit_messages,
        primary_fields=primary_fields,
        law_implied_audits=law_implied_audits,
        best_effort_partial=best_effort_partial,
        default_coord_dimension=coord_dimension,
        law_scale_mode=law_scale_mode,
        state_units=state_units,
        nondim_scales=nondim_scales,
        nondim_scales_overrides=nondim_scales_overrides,
    )


class ResidualEngine:
    """
    Governing laws (Laws.*), optional group specs to enrich state, and model/group closures.

    Entry points:
      - Path A (recommended): provide (model, params, collocation) and a state_builder
        so moju can build state_pred (and derivatives) internally.
      - Path B (advanced): provide state_pred directly.

    Closure policy:
      - **ref_delta** runs when ``state_ref`` is provided **and** :meth:`compute_residuals` is called
        with ``run_mode=\"eval\"`` (default ``run_mode=\"training\"`` ignores ``state_ref`` for
        ref_delta and for the ``data/`` pred−ref block). Unless the spec sets ``include_ref_delta=False``.
      - **implied_delta** runs for **constitutive** specs when ``implied_value_key`` or
        ``implied_fn`` is set; omitted if implied is missing.
      - **implied_delta** is the model-normalised fractional residual
        ``(F(pred) - implied) / (|F(pred)| + eps)`` (see ``closure_registry``); ``ref_delta``
        retains its symmetric / reference normalisation.
      - A spec with no applicable closure does nothing (optional omit log).
      - Law-linked implied rows (see ``moju.monitor.law_implied_diagnostics``) are prepended when
        ``law_implied_audits`` is true (``MonitorConfig`` default). Use optional ``residual_basename``
        for unique flat keys under each category.

    Audit spec shape (constitutive_audit items):
      {
        "name": "sutherland_mu",               # Models.<name>
        "output_key": "mu",                    # state key for F output (ref_delta / implied_delta)
        "state_map": {"T": "T", "mu0": "mu0", "T0": "T0", "S": "S"},  # fn arg -> state key
      }

    Each :meth:`compute_residuals` log entry may include ``coord_snapshot``: a dict with optional
    keys ``x``, ``y``, ``z``, ``t`` (1D float lists) copied from built state when present, for
    spatial dashboards.

    :attr:`last_residuals` references the nested dict from the latest successful
    :meth:`compute_residuals` (``None`` after :meth:`clear_log`) so :func:`visualize` can run as
    ``visualize(engine.log, engine=engine)`` without a separate ``residuals=`` argument.
    """

    def __init__(
        self,
        config: Optional[Any] = None,
        constants: Optional[Dict[str, Any]] = None,
        laws: Optional[List[Dict[str, Any]]] = None,
        groups: Optional[List[Dict[str, Any]]] = None,
        *,
        constitutive_audit: Optional[List[Dict[str, Any]]] = None,
        constitutive_custom: Optional[List[Dict[str, Any]]] = None,
        derived_state_chain: Optional[List[Dict[str, Any]]] = None,
        state_builder: Optional[
            Callable[[Any, Any, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
        ] = None,
        user_fns: Optional[Dict[str, Callable[..., Any]]] = None,
        enable_omit_messages: bool = True,
        primary_fields: Optional[List[str]] = None,
        law_implied_audits: bool = True,
        implied_error_estimates: bool = False,
        best_effort_partial: bool = False,
        default_coord_dimension: int = 1,
        law_scale_mode: str = "auto",
        state_units: str = "nondimensional",
        nondim_scales: Optional[NondimScales] = None,
        nondim_scales_overrides: Optional[Dict[str, Any]] = None,
        state_declarations: Optional[Dict[str, Any]] = None,
        undeclared_keys: str = "warn",
        derivatives: str = "auto",
        bound_checks: Optional[Sequence[Any]] = None,
        implied_metric: Optional[str] = None,
        implied_percentile: Optional[float] = None,
        implied_noise_normalization: Optional[bool] = None,
        regions: Any = None,
        region_names: Optional[Mapping[Any, str]] = None,
        region_min_points: Optional[int] = None,
        conservation_specs: Optional[Sequence[Any]] = None,
        boundary_specs: Optional[Sequence[Any]] = None,
        initial_condition_specs: Optional[Sequence[Any]] = None,
        frame_acceleration: Optional[Any] = None,
        oscillator_specs: Optional[Sequence[Any]] = None,
        force_field_specs: Optional[Sequence[Any]] = None,
        interface_energy_specs: Optional[Sequence[Any]] = None,
        implied_identifiability: str = "legacy",
        implied_patch: Optional[Mapping[str, Any]] = None,
        implied_noise_estimate: str = "spectral_tail",
        implied_conformal: bool = True,
        implied_eiv_gate: bool = True,
        implied_eiv_deattenuate: bool = True,
        profile: Optional[str] = None,
    ):
        law_implied_enabled = bool(law_implied_audits)
        implied_err_enabled = bool(implied_error_estimates)
        cfg_law_scale_mode: Optional[str] = None
        cfg_state_units: Optional[str] = None
        cfg_nondim_overrides: Optional[Dict[str, Any]] = None
        # MonitorConfig convenience
        if config is not None:
            from moju.monitor.config import MonitorConfig, audit_spec_to_engine_dict

            if isinstance(config, MonitorConfig):
                constants = config.constants
                laws = config.laws
                groups = config.groups
                from moju.monitor.types import spec_to_engine_dict

                constitutive_audit = [spec_to_engine_dict(s) for s in config.constitutive_audit]
                constitutive_custom = config.constitutive_custom
                derived_state_chain = list(config.derived_state_chain or [])
                primary_fields = list(config.primary_fields)
                law_implied_enabled = bool(config.law_implied_audits)
                implied_err_enabled = bool(config.implied_error_estimates)
                cfg_law_scale_mode = config.law_scale_mode
                cfg_state_units = config.state_units
                cfg_nondim_overrides = config.nondim_scales
                if config.state_builder is not None and state_builder is None:
                    state_builder = config.state_builder
                if config.state_declarations and state_declarations is None:
                    state_declarations = dict(config.state_declarations)
                undeclared_keys = config.undeclared_keys
                derivatives = config.derivatives
                if config.bound_checks and bound_checks is None:
                    bound_checks = list(config.bound_checks)
                if config.user_fns and user_fns is None:
                    user_fns = dict(config.user_fns)
            else:
                raise TypeError("config must be a MonitorConfig")

        from moju.monitor.types import specs_to_engine_dicts
        from moju.registry import resolve_law_specs

        self.constants = dict(constants or {})
        self.implied_error_estimates = bool(implied_err_enabled)
        # Makers read this flag for the error-aware weakly-viscous guard (2.9.1).
        if self.implied_error_estimates:
            self.constants["implied_error_estimates"] = True
        self.conservation_specs = list(conservation_specs or [])
        self.boundary_specs = list(boundary_specs or [])
        self.initial_condition_specs = list(initial_condition_specs or [])
        self.frame_acceleration = frame_acceleration
        self.oscillator_specs = list(oscillator_specs or [])
        self.force_field_specs = list(force_field_specs or [])
        self.profile = profile
        self.interface_energy_specs = list(interface_energy_specs or [])
        self.implied_identifiability = str(implied_identifiability or "legacy").strip().lower()
        self.implied_patch = dict(implied_patch) if implied_patch else None
        self.implied_noise_estimate = str(implied_noise_estimate or "spectral_tail").strip().lower()
        self.implied_conformal = bool(implied_conformal)
        self.implied_eiv_gate = bool(implied_eiv_gate)
        self.implied_eiv_deattenuate = bool(implied_eiv_deattenuate)
        self.laws_spec = resolve_law_specs(specs_to_engine_dicts(laws))
        self.groups_spec = specs_to_engine_dicts(groups)
        self.constitutive_audit = specs_to_engine_dicts(constitutive_audit)
        li_c, _li_s = merge_law_implied_audit_specs(self.laws_spec, enabled=law_implied_enabled)
        mc, rc = merge_fragment_law_implied_audit_specs(li_c, self.constitutive_audit)
        self.constitutive_audit = mc + rc
        self.constitutive_custom = specs_to_engine_dicts(constitutive_custom)
        self.derived_state_chain = list(derived_state_chain or [])
        self.derived_state_chain = enrich_derived_state_from_constitutive_audits(
            self.constitutive_audit,
            self.groups_spec,
            self.derived_state_chain,
        )
        self.state_builder = state_builder
        self.user_fns = dict(user_fns or {})
        self.enable_omit_messages = bool(enable_omit_messages)
        self.primary_fields = list(primary_fields or ["T", "u", "v", "w", "p", "rho"])
        self.best_effort_partial = bool(best_effort_partial)
        if default_coord_dimension not in (1, 2, 3):
            raise ValueError("default_coord_dimension must be one of {1, 2, 3}")
        self.default_coord_dimension = int(default_coord_dimension)
        self.law_scale_mode = validate_law_scale_mode(
            cfg_law_scale_mode if cfg_law_scale_mode is not None else law_scale_mode
        )
        self.state_units = validate_state_units(
            cfg_state_units if cfg_state_units is not None else state_units
        )
        _nd_ov = cfg_nondim_overrides if cfg_nondim_overrides is not None else nondim_scales_overrides
        self.nondim_scales_overrides: Optional[Dict[str, Any]] = (
            dict(_nd_ov) if _nd_ov else None
        )
        if nondim_scales is not None:
            self.nondim_scales = nondim_scales
        elif self.nondim_scales_overrides and "L_ref" in self.nondim_scales_overrides:
            self.nondim_scales = nondim_scales_from_dict(self.nondim_scales_overrides)
        else:
            self.nondim_scales = None

        from moju.monitor.key_declarations import (
            ENGINE_DEFAULT_DECLARATIONS,
            compile_state_declarations,
            normalize_state_declarations,
            validate_undeclared_keys,
        )
        from moju.monitor.types import BoundCheck

        self.state_declarations = normalize_state_declarations(state_declarations)
        self._declaration_rules = compile_state_declarations(
            {**ENGINE_DEFAULT_DECLARATIONS, **self.state_declarations}
        )
        self.undeclared_keys = validate_undeclared_keys(undeclared_keys)
        self._warned_undeclared: Set[str] = set()
        if derivatives not in ("auto", "supplied_only"):
            raise ValueError(f"derivatives must be 'auto' or 'supplied_only', got {derivatives!r}")
        self.derivatives = derivatives
        self.bound_checks: List[BoundCheck] = [BoundCheck.coerce(b) for b in (bound_checks or [])]
        _bnames = [b.name for b in self.bound_checks]
        if len(set(_bnames)) != len(_bnames):
            raise ValueError(f"bound check names must be unique, got {_bnames}")
        self._scoring_by_key = self._build_scoring_map()
        # Opt-in implied constitutive scoring (Moju 2.2); None → resolve from constants / defaults.
        self.implied_metric = implied_metric
        self.implied_percentile = implied_percentile
        self.implied_noise_normalization = implied_noise_normalization
        from moju.monitor.implied_scoring import resolve_implied_scoring_options
        from moju.monitor.regions import DEFAULT_REGION_MIN_POINTS, validate_region_min_points

        # Validate constructor / constants combination at init (raises on bad values).
        resolve_implied_scoring_options(
            constants=self.constants,
            engine_defaults={
                "implied_metric": implied_metric,
                "implied_percentile": implied_percentile,
                "implied_noise_normalization": implied_noise_normalization,
            },
        )
        # Regions (Moju 2.3): constructor defaults; not accepted via constants.
        self.regions = regions
        self.region_names = dict(region_names) if region_names is not None else None
        self.region_min_points = (
            validate_region_min_points(region_min_points)
            if region_min_points is not None
            else DEFAULT_REGION_MIN_POINTS
        )

        # Config-time validation (low effort)
        def _validate_specs(
            specs: Sequence[Dict[str, Any]],
            registry: Dict[str, Any],
            category: str,
        ) -> None:
            for spec in specs:
                if "name" not in spec:
                    raise ValueError(f"{category} spec missing 'name'")
                name = spec["name"]
                pred_fn_key = spec.get("pred_fn_key")
                pred_state_map = spec.get("pred_state_map")
                reg = registry.get(name)
                if reg is None and pred_fn_key is None:
                    raise ValueError(f"{category} spec name {name!r} is not registered")
                if "output_key" not in spec:
                    raise ValueError(f"{category}:{name} missing 'output_key'")
                if "state_map" not in spec or not isinstance(spec["state_map"], dict):
                    raise ValueError(f"{category}:{name} missing 'state_map' dict")
                if pred_fn_key is not None:
                    if category != "constitutive":
                        raise ValueError(
                            f"{category}:{name} pred_fn_key is only supported for constitutive specs"
                        )
                    if not isinstance(pred_fn_key, str) or not pred_fn_key.strip():
                        raise ValueError(f"{category}:{name} pred_fn_key must be a non-empty string")
                    if pred_state_map is None or not isinstance(pred_state_map, dict):
                        raise ValueError(f"{category}:{name} pred_state_map missing dict")
                    if not pred_state_map:
                        raise ValueError(f"{category}:{name} pred_state_map must be non-empty")
                else:
                    _, arg_names = reg
                    missing_args = [an for an in arg_names if an not in spec["state_map"]]
                    if missing_args:
                        raise ValueError(f"{category}:{name} state_map missing args: {missing_args}")
                ivk = spec.get("implied_value_key")
                ifn = spec.get("implied_fn")
                n_implied = (1 if ivk else 0) + (1 if ifn is not None else 0)
                if n_implied > 1:
                    raise ValueError(
                        f"{category}:{name} use only one of implied_value_key and implied_fn"
                    )
        _validate_specs(self.constitutive_audit, MODEL_FNS, "constitutive")

        self._log: List[Dict[str, Any]] = []
        self._index = 0
        self._last_residuals: Optional[Dict[str, Any]] = None

    @property
    def log(self) -> List[Dict[str, Any]]:
        return self._log

    @property
    def last_residuals(self) -> Optional[Dict[str, Any]]:
        """Nested residual dict from the latest successful :meth:`compute_residuals` (same object)."""
        return self._last_residuals

    def clear_log(self) -> None:
        """Remove all logged steps and reset the step counter.

        Safe to call between training runs; does not alter engine configuration.
        """
        self._log.clear()
        self._index = 0
        self._last_residuals = None

    def _build_scoring_map(self) -> Dict[str, Any]:
        """Flat residual key -> declared :class:`~moju.monitor.types.Scoring`."""
        from moju.monitor.types import Scoring

        out: Dict[str, Any] = {}
        for spec in self.laws_spec:
            sc = Scoring.coerce(spec.get("scoring"))
            if sc is not None:
                out[f"laws/{spec['name']}"] = sc
        for spec in self.constitutive_custom:
            sc = Scoring.coerce(spec.get("scoring"))
            if sc is not None:
                out[f"constitutive/custom/{spec['name']}"] = sc
        for b in self.bound_checks:
            out[f"constitutive/bound/{b.name}/violation"] = b.scoring
        return out

    def _check_undeclared_keys(self, state_built: Mapping[str, Any]) -> None:
        """Dimensional mode: warn (once per key) or raise for keys that would pass through unscaled."""
        from moju.monitor.key_declarations import undeclared_state_keys

        group_outputs = [str(s["output_key"]) for s in self.groups_spec if s.get("output_key")]
        undeclared = undeclared_state_keys(
            state_built.keys(), self.state_declarations, extra_passthrough=group_outputs
        )
        if not undeclared:
            return
        msg = (
            "state_units='dimensional': keys with no scaling rule or declaration are passed to laws "
            f"unscaled: {undeclared}. Declare them with state_declarations={{key: KeyDeclaration(...)}} "
            "(use KeyDeclaration('dimensionless') for keys that are already nondimensional)."
        )
        if self.undeclared_keys == "error":
            raise ValueError(msg)
        new = [k for k in undeclared if k not in self._warned_undeclared]
        if new:
            import warnings

            self._warned_undeclared.update(new)
            warnings.warn(msg, UserWarning, stacklevel=4)

    def _state_builder(
        self,
        state_pred: Dict[str, Any],
        constants_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        c = self.constants if constants_override is None else constants_override
        return _build_state(state_pred, c, self.groups_spec)

    def compute_residuals(
        self,
        state_pred: Optional[Dict[str, Any]] = None,
        state_ref: Optional[Dict[str, Any]] = None,
        *,
        model: Any = None,
        params: Any = None,
        collocation: Optional[Dict[str, Any]] = None,
        log_to_python: bool = True,
        auto_path_b_derivatives: Any = False,
        fill_law_fd: bool = False,
        run_mode: str = "training",
        law_scale_mode: Optional[str] = None,
        state_units: Optional[str] = None,
        nondim_scales: Any = None,
        derivative_metadata: Optional[Dict[str, Any]] = None,
        eval_mask: Any = None,
        eval_mask_label: Optional[str] = None,
        state_pred_alt: Optional[Dict[str, Any]] = None,
        estimate_derivative_error: Optional[bool] = None,
        derivative_error_threshold: Optional[float] = None,
        derivative_error_method: Optional[str] = None,
        point_weights: Any = None,
        weighted_norms: Any = True,
        weighted_safeguard: Any = True,
        safeguard_percentile: Optional[float] = None,
        safeguard_error_aware: bool = False,
        safeguard_deriv_error: Optional[Dict[str, Any]] = None,
        resolution_sensor: Any = False,
        implied_metric: Optional[str] = None,
        implied_percentile: Optional[float] = None,
        implied_noise_normalization: Optional[bool] = None,
        regions: Any = None,
        region_names: Optional[Mapping[Any, str]] = None,
        region_min_points: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Compute residuals.

        Path A: pass (model, params, collocation) and configure engine.state_builder.
        Path B: pass state_pred directly.

        ``run_mode``:
          - ``\"training\"`` (default): **ref_delta** and ``data/`` pred−ref are skipped even if
            ``state_ref`` is passed (use for the optimization loop).
          - ``\"eval\"``: reference **ref_delta** and ``data/`` run when configured.

        ``law_scale_mode``: ``\"auto\"`` (default) term-balance ``scale_k`` for **laws/**, or
        ``\"fixed\"`` (≈1e-2 gauge). Per-call kw overrides the engine default.

        ``state_units``: ``\"nondimensional\"`` (default) or ``\"dimensional\"`` (SI Path B).
        When ``\"dimensional\"``, groups run on physical state, then fields are converted via
        :func:`moju.piratio.nondim.dimensional_to_nd` before laws (see ``nondim_inference``).

        If ``auto_path_b_derivatives`` is True, uses default ``PathBGridConfig`` with
        ``diff_method=\"fd\"`` and Moju 2.0 defaults ``fd_order=4``. If a ``PathBGridConfig``
        instance, uses that layout; set ``diff_method=\"spectral\"`` and ``periodic=True`` for
        periodic Fourier spatial derivatives (temporal ``dt`` / ``dtt`` remain FD). When
        ``fill_law_fd`` is also True, missing **registered** ``Laws.*`` inputs are filled from
        primitives on the same grid. Warnings are appended to the log ``inferred`` list when
        enabled.

        If ``fill_law_fd`` is True, ``auto_path_b_derivatives`` must also be enabled.

        Additive diagnostics (never change tier *thresholds*):
          - ``derivative_metadata``: optional per-key metadata for consistency warnings.
          - ``eval_mask``: boolean array (True = keep). When set, RMS/max for this call use
            masked points only.
          - ``eval_mask_label``: optional string recorded on evaluation-coverage records for
            this mask (provenance only; does not change scores).
          - ``state_pred_alt`` / ``estimate_derivative_error``: opt-in derivative-error estimates.
          - ``point_weights`` / ``weighted_norms`` (Moju 2.0 default ``True``): area-weighted
            R_eff for scoring, with a percentile safeguard (see ``weighted_safeguard``). Use
            ``weighted_norms=False`` / ``\"unweighted\"`` for 1.x-style unweighted scoring.
          - ``weighted_safeguard``: ``True`` (default, percentile safeguard), ``False`` (weighted
            RMS only), or a dict ``{\"method\": \"percentile\"|\"max\"|\"worst_region\", ...}``.
          - ``safeguard_percentile``: percentile for the default percentile safeguard (default
            ``95``; see Phase A3 percentile comparison). Overrides
            ``weighted_safeguard[\"percentile\"]`` when both are set.
          - ``safeguard_error_aware``: opt-in (Phase A4). When True, percentile safeguard
            uses residuals normalized by a pointwise derivative-error field
            (``safeguard_deriv_error`` keyed like residual flat keys, or auto dual-order
            residual difference when Path B FD fill is active). Never raises a tier vs
            the non-normalized safeguard on the same residual.
          - ``resolution_sensor``: opt-in under-resolution report (never changes tiers).
        """
        residuals, entry = self._compute_entry(
            state_pred,
            state_ref,
            model=model,
            params=params,
            collocation=collocation,
            log_to_python=log_to_python,
            auto_path_b_derivatives=auto_path_b_derivatives,
            fill_law_fd=fill_law_fd,
            run_mode=run_mode,
            law_scale_mode=law_scale_mode,
            state_units=state_units,
            nondim_scales=nondim_scales,
            derivative_metadata=derivative_metadata,
            eval_mask=eval_mask,
            eval_mask_label=eval_mask_label,
            state_pred_alt=state_pred_alt,
            estimate_derivative_error=estimate_derivative_error,
            derivative_error_threshold=derivative_error_threshold,
            derivative_error_method=derivative_error_method,
            point_weights=point_weights,
            weighted_norms=weighted_norms,
            weighted_safeguard=weighted_safeguard,
            safeguard_percentile=safeguard_percentile,
            safeguard_error_aware=safeguard_error_aware,
            safeguard_deriv_error=safeguard_deriv_error,
            resolution_sensor=resolution_sensor,
            implied_metric=implied_metric,
            implied_percentile=implied_percentile,
            implied_noise_normalization=implied_noise_normalization,
            regions=regions,
            region_names=region_names,
            region_min_points=region_min_points,
        )
        self._log.append(entry)
        self._index += 1
        self._last_residuals = residuals
        return residuals

    def _compute_entry(
        self,
        state_pred: Optional[Dict[str, Any]] = None,
        state_ref: Optional[Dict[str, Any]] = None,
        *,
        model: Any = None,
        params: Any = None,
        collocation: Optional[Dict[str, Any]] = None,
        log_to_python: bool = True,
        auto_path_b_derivatives: Any = False,
        fill_law_fd: bool = False,
        run_mode: str = "training",
        law_scale_mode: Optional[str] = None,
        state_units: Optional[str] = None,
        nondim_scales: Any = None,
        derivative_metadata: Optional[Dict[str, Any]] = None,
        eval_mask: Any = None,
        eval_mask_label: Optional[str] = None,
        state_pred_alt: Optional[Dict[str, Any]] = None,
        estimate_derivative_error: Optional[bool] = None,
        derivative_error_threshold: Optional[float] = None,
        derivative_error_method: Optional[str] = None,
        point_weights: Any = None,
        weighted_norms: Any = True,
        weighted_safeguard: Any = True,
        safeguard_percentile: Optional[float] = None,
        safeguard_error_aware: bool = False,
        safeguard_deriv_error: Optional[Dict[str, Any]] = None,
        resolution_sensor: Any = False,
        implied_metric: Optional[str] = None,
        implied_percentile: Optional[float] = None,
        implied_noise_normalization: Optional[bool] = None,
        regions: Any = None,
        region_names: Optional[Mapping[Any, str]] = None,
        region_min_points: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Compute residuals and one log entry without touching the engine log."""
        if run_mode not in ("training", "eval"):
            raise ValueError("run_mode must be 'training' or 'eval'")
        if self.derivatives == "supplied_only" and (auto_path_b_derivatives or fill_law_fd):
            raise ValueError(
                "derivatives='supplied_only' cannot be combined with auto_path_b_derivatives or "
                "fill_law_fd; supply every derivative or use derivatives='auto'"
            )
        residuals: Dict[str, Any] = {"laws": {}}
        pb_warn: List[str] = []
        filled_provenance: Dict[str, str] = {}

        if state_pred is None:
            if self.state_builder is None:
                raise ValueError("Path A requires ResidualEngine(state_builder=...)")
            if model is None or params is None or collocation is None:
                raise ValueError("Path A requires model, params, and collocation")
            state_pred = self.state_builder(model, params, collocation, self.constants)

        omitted_msgs: List[str] = []
        inferred_msgs: List[str] = []

        def _maybe_log_omit(msg: str) -> None:
            if self.enable_omit_messages:
                omitted_msgs.append(msg)

        def _maybe_log_infer(msg: str) -> None:
            if self.enable_omit_messages:
                inferred_msgs.append(msg)

        _auto_implied_supported, _auto_implied_manual = supported_auto_implied_laws_for(
            self.laws_spec
        )
        if _auto_implied_manual:
            _maybe_log_infer(
                "law_implied_audits: user-specified constitutive audits required for laws without "
                f"auto implied mapping: {', '.join(_auto_implied_manual)}"
            )

        ref_for_audits = state_ref if run_mode == "eval" else None
        if run_mode == "training" and state_ref is not None:
            _maybe_log_omit(
                "state_ref ignored until run_mode='eval' (ref_delta and data/ are eval-only)"
            )

        eff_law_scale_mode = validate_law_scale_mode(
            law_scale_mode if law_scale_mode is not None else self.law_scale_mode
        )
        eff_state_units = validate_state_units(
            state_units if state_units is not None else self.state_units
        )
        effective_nd_scales: Optional[NondimScales] = None
        nondim_scale_source: Dict[str, str] = {}
        if eff_state_units == "dimensional":
            law_names = [str(s["name"]) for s in self.laws_spec if "name" in s]
            nd_overrides: Dict[str, Any] = dict(self.nondim_scales_overrides or {})
            if isinstance(nondim_scales, dict):
                nd_overrides.update(nondim_scales)
            inferred, nd_src = infer_nondim_scales(
                law_names,
                state_pred,
                self.constants,
                nd_overrides,
                law_specs=self.laws_spec,
                warn_unhinted=self.nondim_scales is None and not isinstance(nondim_scales, NondimScales),
            )
            effective_nd_scales = inferred
            nondim_scale_source = dict(nd_src)
            if self.nondim_scales is not None:
                effective_nd_scales = merge_nondim_scales(
                    effective_nd_scales,
                    nondim_scales_to_dict(self.nondim_scales),
                )
            elif isinstance(nondim_scales, NondimScales):
                effective_nd_scales = merge_nondim_scales(
                    effective_nd_scales,
                    nondim_scales_to_dict(nondim_scales),
                )
            for fld, src in nd_src.items():
                _maybe_log_infer(f"nondim_scales.{fld}: {src}")
            _maybe_log_infer(
                f"state_units=dimensional: inferred NondimScales (time_scale={effective_nd_scales.time_scale!r})"
            )

        def _maybe_nd_convert(state_built: Dict[str, Any]) -> Dict[str, Any]:
            if eff_state_units == "dimensional" and effective_nd_scales is not None:
                self._check_undeclared_keys(state_built)
                return dimensional_to_nd(
                    state_built,
                    effective_nd_scales,
                    extra_rules=self._declaration_rules or None,
                    warn_unknown=False,
                )
            return state_built

        state_for_groups = dict(state_pred)

        def _materialize_user_keys(
            state: Dict[str, Any],
            *,
            needed_keys: Set[str],
            stage: str,
        ) -> None:
            """
            Best-effort: for each missing required key in ``needed_keys``, if a callable is present in
            ``self.user_fns`` under that key, compute and add it to ``state`` (and log inferred).
            Keys are treated as **output state keys**: e.g. key ``'k'`` uses ``user_fns['k']``.
            """
            if not self.user_fns:
                return
            # Multi-pass so dependencies like alpha(k,rho,cp) can resolve after k and rho are built.
            max_passes = max(2, len(needed_keys) * 2)
            missing_inputs_last: Dict[str, List[str]] = {}
            for _ in range(max_passes):
                progressed = False
                for k in sorted(needed_keys):
                    if k in state or k in self.constants:
                        continue
                    fn = self.user_fns.get(k)
                    if fn is None:
                        continue
                    try:
                        sig = inspect.signature(fn)
                    except (TypeError, ValueError):
                        sig = None
                    if sig is None:
                        raise TypeError(
                            f"user_fns[{k!r}] must be a Python callable with an inspectable signature"
                        )
                    kwargs: Dict[str, Any] = {}
                    missing: List[str] = []
                    for p in sig.parameters.values():
                        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                            raise TypeError(
                                f"user_fns[{k!r}] must not use *args/**kwargs; declare explicit inputs"
                            )
                        pn = str(p.name)
                        v = state.get(pn)
                        if v is None:
                            v = self.constants.get(pn)
                        if v is None:
                            missing.append(pn)
                        else:
                            kwargs[pn] = v
                    if missing:
                        # Not computable yet; try again after other keys materialize.
                        missing_inputs_last[str(k)] = list(missing)
                        continue
                    out_v = fn(**kwargs)
                    if out_v is None:
                        continue
                    if isinstance(out_v, str):
                        raise TypeError(
                            f"user_fns[{k!r}] returned a string; expected numeric array-like"
                        )
                    state[k] = out_v
                    progressed = True
                    _maybe_log_infer(f"user_fns({stage}): materialized {k!r} from callable inputs")
                    if str(k) in missing_inputs_last:
                        missing_inputs_last.pop(str(k), None)
                if not progressed:
                    break

            # If a required key has a callable but still can't be computed, raise a targeted error.
            blocked = [
                k
                for k in sorted(needed_keys)
                if k not in state
                and k not in self.constants
                and k in self.user_fns
                and k in missing_inputs_last
            ]
            if blocked and not self.best_effort_partial:
                avail = sorted(set(state.keys()) | set(self.constants.keys()))
                lines = [
                    f"user_fns could not materialize required keys at stage={stage!r}:"
                ]
                for k in blocked[:32]:
                    miss = missing_inputs_last.get(k) or []
                    lines.append(f"- {k!r}: missing inputs {miss}")
                lines.append("")
                lines.append(f"Available keys (state ∪ constants): {avail[:64]}")
                if len(avail) > 64:
                    lines.append(f"... (+{len(avail) - 64} more)")
                raise KeyError("\n".join(lines))
            if blocked and self.best_effort_partial:
                _maybe_log_omit(
                    f"user_fns({stage}) unresolved outputs in best_effort_partial mode: {blocked}"
                )

        if self.derived_state_chain and self.user_fns:
            _rk = all_ref_keys_from_chain(self.derived_state_chain)
            _materialize_user_keys(state_for_groups, needed_keys=_rk, stage="pre_derived")

        if self.derived_state_chain:
            from moju.monitor.derived_state_chain import apply_derived_state_chain

            state_for_groups, _dwarn = apply_derived_state_chain(
                state_for_groups,
                self.constants,
                self.derived_state_chain,
            )
            for w in _dwarn:
                _maybe_log_infer(f"derived_state: {w}")

        def _state_ref_raw_after_derived(sr: Dict[str, Any]) -> Dict[str, Any]:
            s0 = dict(sr)
            if self.derived_state_chain:
                from moju.monitor.derived_state_chain import apply_derived_state_chain

                if self.user_fns:
                    _rkr = all_ref_keys_from_chain(self.derived_state_chain)
                    _materialize_user_keys(s0, needed_keys=_rkr, stage="pre_derived(ref)")
                s0, wr = apply_derived_state_chain(s0, self.constants, self.derived_state_chain)
                for x in wr:
                    _maybe_log_infer(f"derived_state(ref): {x}")
            return s0

        def _merge_state_ref(sr: Dict[str, Any]) -> Dict[str, Any]:
            built = _maybe_nd_convert(
                self._state_builder(_state_ref_raw_after_derived(sr))
            )
            return {**built, **self.constants}

        # Materialize keys needed to run groups (inputs only).
        group_needed: Set[str] = set()
        for spec in self.groups_spec:
            sm = spec.get("state_map") or {}
            if isinstance(sm, dict):
                group_needed |= set(str(v) for v in sm.values())
        # Include transitive deps: a needed key (e.g. 'alpha') may require other user_fns outputs
        # (e.g. 'k', 'rho') to be materialized first.
        group_needed |= set(self.user_fns.keys())
        _materialize_user_keys(state_for_groups, needed_keys=group_needed, stage="pre_groups")

        if self.best_effort_partial:
            state_pred_built = _build_state_best_effort(
                state_for_groups,
                self.constants,
                self.groups_spec,
                log_skip=_maybe_log_omit,
            )
        else:
            state_pred_built = self._state_builder(state_for_groups)
        merged = {**self.constants, **state_pred_built}

        state_pred_built = _maybe_nd_convert(state_pred_built)
        merged = {**self.constants, **state_pred_built}

        if fill_law_fd and not auto_path_b_derivatives:
            raise ValueError(
                "fill_law_fd=True requires auto_path_b_derivatives=True or a PathBGridConfig"
            )

        if auto_path_b_derivatives:
            from moju.monitor.path_b_derivatives import PathBGridConfig, fill_path_b_derivatives

            if auto_path_b_derivatives is True:
                grid = PathBGridConfig(spatial_dimension=self.default_coord_dimension)
                _maybe_log_infer(
                    f"path_b_derivatives: using engine default coord dimension "
                    f"{self.default_coord_dimension}D"
                )
            elif isinstance(auto_path_b_derivatives, PathBGridConfig):
                grid = auto_path_b_derivatives
            else:
                raise TypeError(
                    "auto_path_b_derivatives must be False, True, or a PathBGridConfig instance"
                )
            state_pred_built, pb_warn, filled_provenance = fill_path_b_derivatives(
                state_pred_built,
                constitutive_audit=self.constitutive_audit,
                laws_spec=self.laws_spec,
                constants=self.constants,
                grid=grid,
                copy=False,
                fill_law_recipes=bool(fill_law_fd),
                return_provenance=True,
            )
            merged = {**self.constants, **state_pred_built}
            for w in pb_warn:
                _maybe_log_infer(f"path_b_derivatives: {w}")
                if (
                    self.best_effort_partial
                    and self.default_coord_dimension > 1
                    and ("coord" in w.lower() or "meshgrid" in w.lower() or "separable" in w.lower())
                ):
                    _maybe_log_omit(
                        f"path_b_derivatives hint: configured coord_dimension="
                        f"{self.default_coord_dimension} requires compatible coordinates"
                    )

        # Materialize any remaining required keys for laws/groups/audits (after groups + FD).
        needed_all = self.required_state_keys()
        _materialize_user_keys(state_pred_built, needed_keys=set(needed_all), stage="post_fd")
        merged = {**self.constants, **state_pred_built}

        unresolved_dependencies: List[Dict[str, Any]] = []

        from moju.monitor.derivative_provenance import (
            MissingSuppliedDerivativeError,
            label_provenance,
            law_derivative_inputs,
        )

        deriv_inputs = law_derivative_inputs(self.laws_spec, self.state_declarations)
        if self.derivatives == "supplied_only":
            for law_n, arg_n, key_n in deriv_inputs:
                if merged.get(key_n) is None:
                    raise MissingSuppliedDerivativeError(law_n, arg_n, key_n)
        derivative_provenance = label_provenance(deriv_inputs, merged, filled_provenance)

        for spec in self.laws_spec:
            name = spec["name"]
            state_map = spec["state_map"]
            try:
                kwargs = _kwargs_from_state(
                    merged, self.constants, state_map, law_context=str(name)
                )
            except KeyError as err:
                if self.best_effort_partial:
                    missing = sorted(
                        {
                            str(v)
                            for v in state_map.values()
                            if v not in merged and v not in self.constants
                        }
                    )
                    unresolved_dependencies.append(
                        {
                            "stage": "law",
                            "name": str(name),
                            "missing_keys": missing,
                        }
                    )
                    _maybe_log_omit(
                        f"law:{name} skipped in best_effort_partial mode: missing {missing}"
                    )
                    continue
                if pb_warn:
                    tail = "\n".join(f"  - {w}" for w in pb_warn[:32])
                    raise KeyError(
                        f"{err.args[0]}\n\nFinite-difference / law-FD fill reported:\n{tail}"
                    ) from err
                raise
            fn = _get_fn(spec, Laws)
            residuals["laws"][name] = fn(**kwargs)

        if self.frame_acceleration is not None:
            from moju.monitor.frame_acceleration import (
                _eval_field,
                frame_law_correction,
                inject_frame_into_residuals,
            )
            import numpy as _np

            fa = self.frame_acceleration
            corr = frame_law_correction(fa, state_pred_built)
            if corr is not None and fa.apply_to_laws:
                inject_frame_into_residuals(residuals.get("laws") or {}, corr)
            # Dedicated residual: u_t (+ a_frame when apply_to_laws). Admissible iff ≈ 0.
            u_t = state_pred_built.get("u_t")
            if u_t is not None:
                ut = _np.asarray(u_t, dtype=float)
                a = _np.asarray(_eval_field(fa.a_frame, state_pred_built), dtype=float)
                if fa.apply_to_laws:
                    try:
                        frame_res = ut + a
                    except ValueError:
                        frame_res = ut + _np.reshape(a, ut.shape)
                else:
                    frame_res = ut
                residuals.setdefault("laws", {})["frame_momentum"] = jnp.asarray(frame_res)

        def _run_specs(
            specs: Sequence[Dict[str, Any]],
            *,
            registry: Dict[str, Any],
            category: str,
            debug_collector: Optional[Dict[str, Dict[str, Any]]] = None,
        ) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for spec in specs:
                name = spec["name"]
                output_key = spec.get("output_key")
                state_map = spec.get("state_map") or {}
                has_implied = (
                    bool(spec.get("implied_value_key"))
                    or spec.get("implied_fn") is not None
                )
                missing = sorted(
                    {
                        str(v)
                        for v in state_map.values()
                        if v not in merged and v not in self.constants
                    }
                )
                if missing and self.best_effort_partial:
                    unresolved_dependencies.append(
                        {
                            "stage": category,
                            "name": str(name),
                            "missing_keys": missing,
                        }
                    )
                    _maybe_log_omit(
                        f"{category}:{name} skipped in best_effort_partial mode: missing {missing}"
                    )
                    continue
                if ref_for_audits is None and not has_implied:
                    _maybe_log_omit(
                        f"{category}:{name} omitted: no ref_delta or implied_delta applicable"
                    )
                    continue

                fn = None
                arg_names: Sequence[str] = ()
                # Optional: callable-backed constitutive audit for implied/ref deltas.
                pred_fn_key = spec.get("pred_fn_key")
                if pred_fn_key is not None:
                    if category != "constitutive":
                        continue
                    fn = self.user_fns.get(str(pred_fn_key))
                    if fn is None:
                        raise KeyError(
                            f"constitutive:{name} pred_fn_key {pred_fn_key!r} not found in user_fns; "
                            f"available: {sorted(self.user_fns.keys())}"
                        )
                    pred_state_map = spec.get("pred_state_map") or {}
                    if not isinstance(pred_state_map, dict) or not pred_state_map:
                        raise ValueError(f"constitutive:{name} pred_state_map must be a non-empty dict")
                    state_map = pred_state_map
                    arg_names = list(str(a) for a in pred_state_map.keys())
                else:
                    reg = registry.get(name)
                    if reg is None:
                        raise KeyError(
                            f"{category}:{name} is not a Models.* function or a registered model "
                            "(moju.registry.register_model)"
                        )
                    fn, arg_names = reg
                base = spec.get("residual_basename") or name

                if (
                    ref_for_audits is not None
                    and output_key is not None
                    and spec.get("include_ref_delta", True)
                ):
                    arr = compute_ref_delta(
                        fn=fn,
                        arg_names=arg_names,
                        output_key=output_key,
                        state_map=state_map,
                        state_pred=merged,
                        state_ref=_merge_state_ref(ref_for_audits),
                        constants=self.constants,
                        ref_delta_ref_key=spec.get("ref_delta_ref_key"),
                    )
                    if arr is not None:
                        out[f"{base}/ref_delta"] = jnp.asarray(arr)

                if has_implied:
                    arr, debug = compute_implied_delta_with_debug(
                        fn=fn,
                        arg_names=arg_names,
                        state_map=state_map,
                        state_pred=merged,
                        constants=self.constants,
                        implied_value_key=spec.get("implied_value_key"),
                        implied_fn=spec.get("implied_fn"),
                        output_key=output_key,
                    )
                    if arr is not None:
                        out[f"{base}/implied_delta"] = jnp.asarray(arr)
                    if debug is not None and debug_collector is not None:
                        # Parse law name from residual_basename ("<model>/law_<law>") when present
                        law_name = None
                        if isinstance(base, str) and "/law_" in base:
                            try:
                                law_name = base.split("/law_", 1)[1]
                            except Exception:  # noqa: BLE001
                                law_name = None
                        debug["law_name"] = law_name
                        debug["category"] = category
                        debug["model_name"] = str(name)
                        debug["state_map"] = dict(state_map)
                        # Host path: materialize tracer-friendly identifiability scalars.
                        if log_to_python and (
                            "identifiable" in debug or debug.get("status") == "not_identifiable"
                        ):
                            debug.update(
                                materialize_identifiability_meta(
                                    {
                                        "identifiable": debug.get("identifiable", True),
                                        "status": debug.get("status"),
                                        "excluded_fraction": debug.get("excluded_fraction"),
                                        "n_identifiable": debug.get("n_identifiable"),
                                        "n_total": debug.get("n_total"),
                                        "reason": debug.get("reason"),
                                    }
                                )
                            )
                        if self.implied_error_estimates and law_name:
                            from moju.monitor.fd_stencils import DEFAULT_FD_ORDER
                            from moju.monitor.implied_error_estimates import (
                                enrich_implied_debug_with_error_estimates,
                            )

                            fd_order = int(
                                self.constants.get("implied_error_fd_order", DEFAULT_FD_ORDER)
                            )
                            periodic = bool(
                                self.constants.get("implied_error_periodic", False)
                            )
                            debug = enrich_implied_debug_with_error_estimates(
                                debug,
                                state=merged,
                                constants=self.constants,
                                law_name=law_name,
                                fd_order=fd_order,
                                periodic=periodic,
                            )
                            from moju.monitor.implied_verdicts import (
                                enrich_debug_with_verdicts,
                            )

                            rho = float(
                                self.constants.get("coarse_grid_warning_rho", 0.5)
                            )
                            f_cg = float(
                                self.constants.get("coarse_grid_warning_f", 0.25)
                            )
                            debug = enrich_debug_with_verdicts(
                                debug,
                                constants=self.constants,
                                law_name=law_name,
                                rho=rho,
                                f=f_cg,
                                emit_warning=True,
                            )
                            if self.implied_identifiability == "calibrated_patch":
                                from moju.monitor.implied_calibrated_patch import (
                                    enrich_debug_with_calibrated_patch,
                                )

                                num = debug.get("rhs", debug.get("numerator"))
                                den = debug.get("basis", debug.get("denominator"))
                                noise_field = None
                                for k in ("T", "u", "rho", "primary"):
                                    if k in merged:
                                        noise_field = merged[k]
                                        break
                                if num is not None and den is not None and noise_field is not None:
                                    s = float(self.constants.get("implied_conformal_scale", 1.0))
                                    cstatus = (
                                        "user"
                                        if "implied_conformal_scale" in self.constants
                                        else "s_default_uncalibrated"
                                    )
                                    if not self.implied_conformal:
                                        s = 1.0
                                        cstatus = "s_default_uncalibrated"
                                    debug = enrich_debug_with_calibrated_patch(
                                        debug,
                                        numerator=num,
                                        denominator=den,
                                        field_for_noise=noise_field,
                                        constants=self.constants,
                                        law_name=law_name,
                                        conformal_s=s,
                                        noise_method=self.implied_noise_estimate,
                                        eiv_gate=self.implied_eiv_gate,
                                        eiv_deattenuate=self.implied_eiv_deattenuate,
                                        conformal_status=cstatus,
                                    )
                        debug_collector[base] = debug

            return out

        closure_debug: Dict[str, Dict[str, Any]] = {}
        if self.constitutive_audit or self.constitutive_custom or self.bound_checks:
            c = _run_specs(
                self.constitutive_audit,
                registry=MODEL_FNS,
                category="constitutive",
                debug_collector=closure_debug,
            )
            if self.constitutive_custom:
                for spec in self.constitutive_custom:
                    cname = spec["name"]
                    arr = spec["fn"](merged, self.constants)
                    if arr is not None:
                        c[f"custom/{cname}"] = jnp.asarray(arr)
            for bc in self.bound_checks:
                try:
                    viol, bdebug = _evaluate_bound_check(bc, merged, self.constants)
                except KeyError as err:
                    if not self.best_effort_partial:
                        raise
                    unresolved_dependencies.append(
                        {"stage": "bound", "name": bc.name, "missing_keys": [str(bc.value_key)]}
                    )
                    _maybe_log_omit(f"bound:{bc.name} skipped in best_effort_partial mode: {err}")
                    continue
                bkey = f"bound/{bc.name}/violation"
                c[bkey] = viol
                closure_debug[bkey] = bdebug
            if c:
                residuals["constitutive"] = c
        if closure_debug:
            # Sidecar (not part of the flattened/log residuals; surfaced for visualisation)
            residuals["closure_debug"] = closure_debug

        conservation_budgets: List[Dict[str, Any]] = []
        if self.conservation_specs:
            from moju.monitor.conservation import attach_conservation_residuals
            from moju.monitor.frame_acceleration import apply_frame_source_to_state

            cons_state = apply_frame_source_to_state(state_pred_built, self.frame_acceleration)
            conservation_budgets = attach_conservation_residuals(
                residuals,
                cons_state,
                conservation_specs=self.conservation_specs,
                constants=self.constants,
            )

        violation_locations: List[Dict[str, Any]] = []
        if self.boundary_specs or self.initial_condition_specs:
            from moju.monitor.boundary_ic import attach_boundary_ic_residuals

            violation_locations = attach_boundary_ic_residuals(
                residuals,
                merged,
                boundary_specs=self.boundary_specs,
                initial_condition_specs=self.initial_condition_specs,
                constants=self.constants,
            )

        oscillator_rows: List[Dict[str, Any]] = []
        if self.oscillator_specs:
            from moju.monitor.oscillator import attach_oscillator_residuals

            oscillator_rows = attach_oscillator_residuals(
                residuals,
                state_pred_built,
                oscillator_specs=self.oscillator_specs,
            )

        force_field_rows: List[Dict[str, Any]] = []
        if self.force_field_specs:
            from moju.monitor.force_field import attach_force_field_residuals

            force_field_rows = attach_force_field_residuals(
                residuals,
                state_pred_built,
                force_field_specs=self.force_field_specs,
                constants=self.constants,
            )

        interface_energy_rows: List[Dict[str, Any]] = []
        if self.interface_energy_specs:
            from moju.monitor.interface_energy import attach_interface_energy

            interface_energy_rows = attach_interface_energy(
                residuals,
                state_pred_built,
                interface_energy_specs=self.interface_energy_specs,
            )

        if ref_for_audits is not None:
            state_ref_built = _maybe_nd_convert(
                self._state_builder(_state_ref_raw_after_derived(ref_for_audits))
            )
            common = set(state_pred_built.keys()) & set(state_ref_built.keys())
            residuals["data"] = {
                k: jnp.asarray(state_ref_built[k]) - jnp.asarray(state_pred_built[k])
                for k in common
            }

        flat = _flatten_residual_dict(residuals)
        unmasked_flat = flat
        mask_meta: Dict[str, Any] = {}
        if eval_mask is not None:
            from moju.monitor.eval_mask import mask_flat_residuals, mask_provenance

            flat = mask_flat_residuals(flat, eval_mask)
            mask_meta = mask_provenance(eval_mask)
        from moju.monitor.evaluation_coverage import coverage_map_from_flat

        evaluation_coverage = coverage_map_from_flat(
            flat,
            eval_mask=eval_mask,
            eval_mask_label=eval_mask_label,
            mask_meta=mask_meta or None,
            unmasked_flat=unmasked_flat,
            closure_debug=closure_debug or None,
        )
        rms_per_key = _rms_per_key(flat, to_python=log_to_python)
        r_max_per_key = _max_per_key(flat, to_python=log_to_python, scoring=self._scoring_by_key)

        # --- Weighted norms (Moju 2.0 default) + optional percentile safeguard ---
        wn_mode = weighted_norms
        if wn_mode is True:
            wn_mode = "score"
        elif wn_mode is False or wn_mode is None:
            wn_mode = "off"
        elif isinstance(wn_mode, str):
            wn_mode = wn_mode.strip().lower()
            if wn_mode in ("unweighted", "false", "off"):
                wn_mode = "off"
            elif wn_mode in ("true", "weighted", "score"):
                wn_mode = "score"
            elif wn_mode != "report":
                raise ValueError(
                    "weighted_norms must be True, False, 'report', 'score', or 'unweighted'"
                )
        else:
            raise ValueError(
                "weighted_norms must be True, False, 'report', 'score', or 'unweighted'"
            )

        from moju.monitor.weighted_safeguard import DEFAULT_PERCENTILE as _DEFAULT_SG_PCT

        sg_cfg: Dict[str, Any] = {}
        if weighted_safeguard is True:
            sg_cfg = {"method": "percentile", "percentile": float(_DEFAULT_SG_PCT)}
        elif weighted_safeguard is False or weighted_safeguard is None:
            sg_cfg = {}
        elif isinstance(weighted_safeguard, dict):
            sg_cfg = dict(weighted_safeguard)
            if "method" not in sg_cfg:
                sg_cfg["method"] = "percentile"
        elif isinstance(weighted_safeguard, str):
            sg_cfg = {"method": weighted_safeguard.strip().lower()}
        else:
            raise ValueError(
                "weighted_safeguard must be True, False, a method name, or a dict"
            )
        if safeguard_percentile is not None:
            if not sg_cfg:
                sg_cfg = {"method": "percentile"}
            sg_cfg["percentile"] = float(safeguard_percentile)
        elif sg_cfg.get("method") in ("percentile", "p", "pct") and "percentile" not in sg_cfg:
            sg_cfg["percentile"] = float(_DEFAULT_SG_PCT)

        weights_arr = None
        rms_weighted: Optional[Dict[str, Any]] = None
        rms_unweighted_sidecar: Optional[Dict[str, Any]] = None
        safeguard_per_key: Optional[Dict[str, Any]] = None
        weighted_norm_note: Optional[str] = None
        if wn_mode != "off" or point_weights is not None:
            from moju.monitor.weighted_norms import (
                weighted_r_eff_scalar,
                weights_from_state,
            )

            if point_weights is not None:
                weights_arr = jnp.asarray(point_weights, dtype=float)
            else:
                weights_arr = weights_from_state(merged)
            # When eval_mask compacted residuals, select matching weight samples
            if weights_arr is not None and eval_mask is not None:
                from moju.monitor.eval_mask import apply_mask_to_residual

                try:
                    weights_arr = jnp.asarray(
                        apply_mask_to_residual(weights_arr, eval_mask), dtype=float
                    )
                except ValueError:
                    weighted_norm_note = (
                        "weighted_norms: could not align point_weights with eval_mask; "
                        "keeping unweighted rms"
                    )
                    weights_arr = None
            if weights_arr is not None:
                from moju.monitor.weighted_safeguard import (
                    combine_weighted_and_safeguard,
                    compute_safeguard_stat,
                )

                rms_weighted = {}
                scoring_rms: Dict[str, Any] = {}
                safeguard_per_key = {}
                for key, arr in flat.items():
                    rw = weighted_r_eff_scalar(
                        arr,
                        weights_arr,
                        jitter_sq=float(R_EFF_RMS_JITTER_SQ),
                        q_power=float(R_EFF_Q_POWER),
                        scale_eps=float(_SCALE_EPS),
                    )
                    rw_f = float(jax.device_get(rw)) if log_to_python else rw
                    rms_weighted[key] = rw_f
                    if sg_cfg and wn_mode == "score":
                        sg_kwargs = dict(sg_cfg)
                        if safeguard_error_aware:
                            sg_kwargs["error_aware"] = True
                            if (
                                safeguard_deriv_error is not None
                                and key in safeguard_deriv_error
                            ):
                                sg_kwargs["deriv_error_field"] = safeguard_deriv_error[
                                    key
                                ]
                            sg_kwargs.setdefault("scale_k", 1.0)
                        sg = compute_safeguard_stat(arr, weights_arr, **sg_kwargs)
                        safeguard_per_key[key] = {
                            k: v for k, v in sg.items() if k != "detail"
                        }
                        if "detail" in sg:
                            safeguard_per_key[key]["worst_region"] = (
                                sg["detail"].get("worst_region")
                            )
                            safeguard_per_key[key]["stat"] = sg["stat"]
                        scoring_rms[key] = combine_weighted_and_safeguard(
                            float(rw_f), float(sg["stat"])
                        )
                    else:
                        scoring_rms[key] = rw_f
                if wn_mode == "score":
                    rms_unweighted_sidecar = dict(rms_per_key)
                    # Primary rms for scoring = max(weighted R_eff, safeguard_stat)
                    rms_per_key = scoring_rms
            elif wn_mode in ("score", "report") and not weighted_norm_note:
                weighted_norm_note = (
                    "weighted_norms requested but no point_weights / "
                    "inferable structured coordinates; keeping unweighted rms"
                )
        state_ref_built_for_scale = None
        if ref_for_audits is not None:
            state_ref_built_for_scale = _maybe_nd_convert(
                self._state_builder(_state_ref_raw_after_derived(ref_for_audits))
            )
        scale_per_key, scale_source_per_key = _state_derived_scale_per_key(
            flat.keys(),
            merged,
            self.laws_spec,
            self.constitutive_audit,
            state_ref_built_for_scale,
            to_python=log_to_python,
            law_scale_mode=eff_law_scale_mode,
            nondim_scales=effective_nd_scales or self.nondim_scales,
            constants=self.constants,
            scoring=self._scoring_by_key,
        )

        # --- Additive diagnostics (sidecars; do not alter tier cutoffs) ---
        diagnostic_warnings: List[str] = []
        if weighted_norm_note:
            diagnostic_warnings.append(weighted_norm_note)
        from moju.monitor.derivative_metadata import (
            check_derivative_consistency,
            merge_provenance_with_metadata,
            normalize_derivative_metadata,
        )
        from moju.monitor.term_breakdown import build_term_breakdown

        meta_norm = normalize_derivative_metadata(derivative_metadata)
        if meta_norm:
            diagnostic_warnings.extend(
                check_derivative_consistency(self.laws_spec, meta_norm)
            )

        term_breakdown = build_term_breakdown(
            self.laws_spec,
            residuals.get("laws") or {},
            merged,
            self.constants,
            scale_per_key=scale_per_key,
            scale_source_per_key=scale_source_per_key,
            mask=eval_mask,
            nondim_scales=effective_nd_scales or self.nondim_scales,
        )

        do_err = bool(estimate_derivative_error) if estimate_derivative_error is not None else False
        if not do_err:
            try:
                from moju.monitor.path_b_derivatives import PathBGridConfig as _PBC

                if isinstance(auto_path_b_derivatives, _PBC):
                    do_err = bool(auto_path_b_derivatives.estimate_derivative_error)
            except Exception:  # noqa: BLE001
                pass

        derivative_error_report: Optional[Dict[str, Any]] = None
        if do_err or state_pred_alt is not None:
            from moju.monitor.derivative_error import (
                DEFAULT_DERIVATIVE_ERROR_RATIO,
                build_derivative_error_report,
                estimate_derivative_errors,
                estimate_errors_dual_spacing,
                fill_dual_spacing_alternate,
            )
            from moju.monitor.path_b_derivatives import PathBGridConfig, fill_path_b_derivatives
            from dataclasses import replace

            thr = (
                float(derivative_error_threshold)
                if derivative_error_threshold is not None
                else DEFAULT_DERIVATIVE_ERROR_RATIO
            )
            err_method = (derivative_error_method or "stencil_order").strip().lower()
            if err_method not in ("stencil_order", "dual_spacing", "both"):
                raise ValueError(
                    "derivative_error_method must be 'stencil_order', 'dual_spacing', or 'both'"
                )
            primary_for_err: Dict[str, Any] = dict(state_pred_built)
            err_keys: Dict[str, Dict[str, float]] = {}
            methods_run: List[str] = []

            if state_pred_alt is not None:
                err_keys.update(
                    estimate_derivative_errors(
                        primary_for_err, dict(state_pred_alt), order=2
                    )
                )
                methods_run.append("state_pred_alt")

            grid_hi = None
            if auto_path_b_derivatives is True:
                grid_hi = PathBGridConfig(spatial_dimension=self.default_coord_dimension)
            elif isinstance(auto_path_b_derivatives, PathBGridConfig):
                grid_hi = auto_path_b_derivatives

            prim = {
                k: v
                for k, v in state_pred_built.items()
                if not any(
                    str(k).endswith(s) for s in ("_t", "_tt", "_grad", "_laplacian")
                )
            }

            if do_err and grid_hi is not None and err_method in ("stencil_order", "both"):
                from moju.monitor.fd_stencils import effective_fd_order as _eff_fd

                _fo = _eff_fd(grid_hi.fd_order)
                if _fo in (4, 6):
                    grid_alt = replace(
                        grid_hi, fd_order=2, estimate_derivative_error=False
                    )
                else:
                    grid_alt = replace(
                        grid_hi, fd_order=4, estimate_derivative_error=False
                    )
                try:
                    filled_alt, _, _ = fill_path_b_derivatives(
                        prim,
                        laws_spec=self.laws_spec,
                        constants=self.constants,
                        grid=grid_alt,
                        copy=True,
                        fill_law_recipes=bool(fill_law_fd),
                        return_provenance=True,
                    )
                    err_keys.update(
                        estimate_derivative_errors(
                            primary_for_err, filled_alt, order=2
                        )
                    )
                    methods_run.append("stencil_order")
                except Exception as err:  # noqa: BLE001
                    diagnostic_warnings.append(
                        f"derivative_error: stencil_order alternate fill failed: {err}"
                    )

            if do_err and grid_hi is not None and err_method in ("dual_spacing", "both"):
                try:
                    coarse = fill_dual_spacing_alternate(
                        prim,
                        laws_spec=self.laws_spec,
                        constants=self.constants,
                        grid=grid_hi,
                        fill_law_recipes=bool(fill_law_fd),
                    )
                    meta = coarse.pop("_dual_spacing_meta", {}) or {}
                    ndim = int(meta.get("spatial_ndim", self.default_coord_dimension))
                    dual = estimate_errors_dual_spacing(
                        primary_for_err,
                        coarse,
                        spatial_ndim=ndim,
                        order=2,
                    )
                    # Prefer max error when both methods report the same key
                    for k, stats in dual.items():
                        if k not in err_keys or float(stats.get("error_rms", 0)) > float(
                            err_keys[k].get("error_rms", 0)
                        ):
                            err_keys[k] = stats
                    methods_run.append("dual_spacing")
                except Exception as err:  # noqa: BLE001
                    diagnostic_warnings.append(
                        f"derivative_error: dual_spacing alternate fill failed: {err}"
                    )

            if err_keys:
                derivative_error_report = build_derivative_error_report(
                    self.laws_spec,
                    residuals.get("laws") or {},
                    err_keys,
                    threshold=thr,
                )
                derivative_error_report["methods"] = methods_run
                for law_n, info in (derivative_error_report.get("per_law") or {}).items():
                    if info.get("residual_may_be_dominated_by_derivative_error"):
                        diagnostic_warnings.append(
                            f"derivative_error: law {law_n!r} residual may be dominated "
                            f"by derivative error "
                            f"(error/residual="
                            f"{info.get('error_over_residual')}, threshold={thr})."
                        )

        # Compact identifiability flags for law-linked implied rows (no heavy tensors).
        implied_identifiability: Dict[str, Any] = {}
        for bn, dbg in closure_debug.items():
            if not isinstance(dbg, dict):
                continue
            if "identifiable" in dbg or dbg.get("status") == "not_identifiable":
                compact = materialize_identifiability_meta(
                    {
                        "identifiable": dbg.get("identifiable", True),
                        "status": dbg.get("status"),
                        "excluded_fraction": dbg.get("excluded_fraction"),
                        "n_identifiable": dbg.get("n_identifiable"),
                        "n_total": dbg.get("n_total"),
                        "conditioning_threshold": dbg.get("conditioning_threshold"),
                        "fit_quality_threshold": dbg.get("fit_quality_threshold"),
                        "reason": dbg.get("reason"),
                    }
                )
                implied_identifiability[str(bn)] = compact

        # Opt-in robust scoring for constitutive implied_delta (defaults = 2.1).
        from moju import __version__ as _moju_version
        from moju.monitor.implied_scoring import (
            implied_scoring_settings_payload,
            resolve_implied_scoring_options,
            score_implied_delta_array,
        )

        implied_scoring_opts = resolve_implied_scoring_options(
            constants=self.constants,
            engine_defaults={
                "implied_metric": self.implied_metric,
                "implied_percentile": self.implied_percentile,
                "implied_noise_normalization": self.implied_noise_normalization,
            },
            implied_metric=implied_metric,
            implied_percentile=implied_percentile,
            implied_noise_normalization=implied_noise_normalization,
        )
        implied_scoring_settings = implied_scoring_settings_payload(
            implied_scoring_opts, moju_version=_moju_version
        )
        implied_scoring: Dict[str, Any] = {}
        for k, arr in flat.items():
            if not (str(k).startswith("constitutive/") and str(k).endswith("/implied_delta")):
                continue
            bn = str(k)[len("constitutive/") : -len("/implied_delta")]
            dbg = closure_debug.get(bn) if isinstance(closure_debug.get(bn), dict) else {}
            v_eff, r_max_raw, meta = score_implied_delta_array(
                arr, dbg, implied_scoring_opts
            )
            # Keep entry["r_max"] as the raw worst-point of unnormalized δ.
            if log_to_python:
                r_max_per_key[k] = float(r_max_raw)
                meta = {
                    **meta,
                    "r_max_raw": float(r_max_raw),
                    "v_eff": float(v_eff) if math.isfinite(v_eff) else float("nan"),
                }
            else:
                r_max_per_key[k] = r_max_raw
            implied_scoring[k] = meta

        entry: Dict[str, Any] = {
            "index": self._index,
            "rms": rms_per_key,
            "r_max": r_max_per_key,
            "scale": scale_per_key,
            "scale_source": scale_source_per_key,
            "run_mode": run_mode,
            "constants": dict(self.constants),
            "monitor_settings": {
                "law_scale_mode": eff_law_scale_mode,
                "state_units": eff_state_units,
                "implied_scoring": implied_scoring_settings,
            },
            "implied_scoring_settings": implied_scoring_settings,
        }
        if implied_scoring:
            entry["implied_scoring"] = implied_scoring
        if implied_identifiability:
            entry["implied_identifiability"] = implied_identifiability
        if nondim_scale_source:
            entry["nondim_scale_source"] = nondim_scale_source
        if effective_nd_scales is not None:
            entry["nondim_scales"] = nondim_scales_to_dict(effective_nd_scales)
        if omitted_msgs:
            entry["omitted"] = omitted_msgs
        if inferred_msgs:
            entry["inferred"] = inferred_msgs
        if unresolved_dependencies:
            entry["unresolved_dependencies"] = unresolved_dependencies
        if derivative_provenance:
            entry["derivative_provenance"] = derivative_provenance
        if meta_norm:
            entry["derivative_metadata"] = meta_norm
            entry["derivative_provenance_ext"] = merge_provenance_with_metadata(
                derivative_provenance, meta_norm
            )
        if term_breakdown:
            entry["term_breakdown"] = term_breakdown
        if derivative_error_report is not None:
            entry["derivative_error"] = derivative_error_report
        if mask_meta:
            entry["eval_mask"] = mask_meta
        if evaluation_coverage:
            entry["evaluation_coverage"] = evaluation_coverage
        if rms_weighted is not None:
            entry["rms_weighted"] = rms_weighted
            entry["weighted_norms"] = {
                "mode": wn_mode if wn_mode != "off" else "report",
                "scoring_uses_weights": wn_mode == "score",
                "weight_source": (
                    "user" if point_weights is not None else "trapezoid_from_coords"
                ),
                "safeguard": sg_cfg or None,
            }
        if safeguard_per_key:
            entry["weighted_safeguard"] = safeguard_per_key
        if rms_unweighted_sidecar is not None:
            entry["rms_unweighted"] = rms_unweighted_sidecar
        # Resolution sensor (diagnostic only)
        rs_warned = False
        if resolution_sensor:
            from moju.monitor.resolution_sensor import build_resolution_sensor_report

            rs_kw: Dict[str, Any] = {}
            if isinstance(resolution_sensor, dict):
                rs_kw = dict(resolution_sensor)
            try:
                rs_report = build_resolution_sensor_report(merged, **rs_kw)
                entry["resolution_sensor"] = rs_report
                for w in rs_report.get("warnings") or []:
                    diagnostic_warnings.append(w)
                    rs_warned = True
            except Exception as err:  # noqa: BLE001
                diagnostic_warnings.append(f"resolution_sensor failed: {err}")

        # Safeguard masking / boundary-spike diagnostics (never change tiers)
        if (
            wn_mode == "score"
            and weights_arr is not None
            and sg_cfg
            and flat
        ):
            from moju.monitor.weighted_safeguard import build_safeguard_diagnostic_warnings

            fd_ord = 4
            try:
                from moju.monitor.path_b_derivatives import PathBGridConfig as _PBC
                from moju.monitor.fd_stencils import effective_fd_order

                if isinstance(auto_path_b_derivatives, _PBC):
                    eo = effective_fd_order(auto_path_b_derivatives.fd_order)
                    if eo is not None:
                        fd_ord = int(eo)
            except Exception:  # noqa: BLE001
                pass
            der_flagged_laws = set()
            if derivative_error_report is not None:
                for law_n, info in (derivative_error_report.get("per_law") or {}).items():
                    if info.get("residual_may_be_dominated_by_derivative_error"):
                        der_flagged_laws.add(str(law_n))
            for key, arr in flat.items():
                sk = float(scale_per_key.get(key, 1.0) or 1.0)
                scoring_r = float(rms_per_key.get(key, float("nan")))
                law_name = None
                if str(key).startswith("laws/"):
                    law_name = str(key).split("/", 1)[1]
                der_flag = bool(law_name and law_name in der_flagged_laws)
                for w in build_safeguard_diagnostic_warnings(
                    arr,
                    weights_arr,
                    scale_k=sk,
                    scoring_r=scoring_r,
                    key=str(key),
                    high_threshold=float(ADM_HIGH_THRESHOLD),
                    fd_order=fd_ord,
                    derivative_error_flagged=der_flag,
                    resolution_sensor_warned=rs_warned,
                ):
                    diagnostic_warnings.append(w)

        if diagnostic_warnings:
            entry["diagnostic_warnings"] = diagnostic_warnings
            for w in diagnostic_warnings:
                _maybe_log_infer(w)
        from moju.registry import law_sources_for_specs

        law_sources = law_sources_for_specs(self.laws_spec)
        if law_sources:
            entry["law_sources"] = law_sources
        entry_scoring = {k: s.to_dict() for k, s in self._scoring_by_key.items() if k in flat}
        if entry_scoring:
            entry["scoring"] = entry_scoring
        if "coord_snapshot" not in entry:
            cs = _coord_snapshot_from_merged(merged)
            if cs:
                entry["coord_snapshot"] = cs

        # Per-region fit/score (Moju 2.3). Global scores above are unchanged.
        eff_regions = self.regions if regions is None else regions
        eff_region_names = self.region_names if region_names is None else region_names
        from moju.monitor.regions import (
            DEFAULT_REGION_MIN_POINTS,
            compute_region_results,
            normalize_regions,
            validate_region_min_points,
        )

        eff_rmin = (
            validate_region_min_points(region_min_points)
            if region_min_points is not None
            else int(self.region_min_points or DEFAULT_REGION_MIN_POINTS)
        )
        if eff_regions is not None:
            # Infer point count from a primary residual if available.
            ref_shape = None
            for _k, _arr in flat.items():
                a = jnp.asarray(_arr)
                if a.size > 0:
                    if a.ndim >= 2 and a.shape[-1] in (2, 3):
                        ref_shape = a.shape[:-1]
                    else:
                        ref_shape = a.shape
                    break
            normalized = normalize_regions(
                eff_regions,
                reference_shape=ref_shape,
                region_names=eff_region_names,
            )
            region_block = compute_region_results(
                residual_dict=residuals,
                entry=entry,
                normalized_regions=normalized,
                region_min_points=eff_rmin,
                implied_scoring_opts=implied_scoring_opts,
                moju_version=_moju_version,
            )
            entry["region_results"] = region_block
            ms = dict(entry.get("monitor_settings") or {})
            ms["regions"] = region_block.get("provenance")
            entry["monitor_settings"] = ms

        # Global percentile adequacy (independent of whether regions were set).
        if str(implied_scoring_opts.get("implied_metric", "")) == "percentile":
            from moju.monitor.regions import percentile_tail_adequacy

            n_global = None
            for _k, _arr in flat.items():
                a = jnp.asarray(_arr)
                if a.size == 0:
                    continue
                if a.ndim >= 2 and a.shape[-1] in (2, 3):
                    n_global = int(math.prod(a.shape[:-1]))
                else:
                    n_global = int(a.size)
                break
            if n_global is not None:
                entry["percentile_adequacy"] = percentile_tail_adequacy(
                    n_global,
                    float(implied_scoring_opts.get("implied_percentile", 95.0)),
                )

        if conservation_budgets:
            entry["conservation_budgets"] = list(conservation_budgets)

        if oscillator_rows:
            entry["oscillator_reports"] = list(oscillator_rows)
        if force_field_rows:
            entry["force_field_reports"] = list(force_field_rows)
        if interface_energy_rows:
            entry["interface_energy_reports"] = list(interface_energy_rows)

        if violation_locations:
            entry["violation_locations"] = list(violation_locations)

        return residuals, entry

    def required_state_keys(
        self,
        *,
        include_groups: bool = True,
        include_laws: bool = True,
        include_audits: bool = True,
    ) -> Set[str]:
        keys: Set[str] = set()
        if include_laws:
            for spec in self.laws_spec:
                keys |= set((spec.get("state_map") or {}).values())
        if include_groups:
            for spec in self.groups_spec:
                keys |= set((spec.get("state_map") or {}).values())
                ok = spec.get("output_key")
                if ok:
                    keys.add(ok)
        if include_audits:
            for spec in self.constitutive_audit:
                keys |= set((spec.get("state_map") or {}).values())
                ok = spec.get("output_key")
                if ok:
                    keys.add(ok)
                ivk = spec.get("implied_value_key")
                if ivk:
                    keys.add(ivk)
            for bc in self.bound_checks:
                if bc.value_key:
                    keys.add(bc.value_key)
        keys |= all_ref_keys_from_chain(self.derived_state_chain)
        keys -= keys_produced_by_chain(self.derived_state_chain)
        return keys


def evaluate(
    engine: ResidualEngine,
    candidates: Sequence[Mapping[str, Any]],
    *,
    state_refs: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
    run_mode: str = "eval",
    r_ref: Optional[Dict[str, float]] = None,
    return_residuals: bool = False,
    implied_metric: Optional[str] = None,
    implied_percentile: Optional[float] = None,
    implied_noise_normalization: Optional[bool] = None,
    regions: Any = None,
    region_names: Optional[Mapping[Any, str]] = None,
    region_min_points: Optional[int] = None,
    evaluate_debug_loop: bool = False,
    nonfinite_policy: Optional[str] = None,
    eval_mask_label: Optional[str] = None,
    **compute_kwargs: Any,
) -> List[Dict[str, Any]]:
    """
    One :func:`audit` report per candidate; ``engine.log`` is not modified.

    Same-shaped candidates are scored in one :func:`jax.jit` / :func:`jax.vmap` call
    (``report["execution"] == "batched"``), including when ``regions`` is set (masks are
    static across the batch) and when opt-in implied scoring is used without regions.
    Path B / ``fill_law_fd`` is loop-only. With ``regions`` and/or opt-in scoring,
    batching is required unless ``evaluate_debug_loop=True`` (no silent fallback).

    Opt-in side specs (``BoundarySpec``, ``InitialConditionSpec``, ``ConservationSpec``,
    ``FrameAccelerationSpec``, ``ForceFieldSpec``, ``OscillatorSpec``) are applied on the
    batched path via the same host attach helpers as :meth:`ResidualEngine._compute_entry`
    (2.9.1). They are never silently omitted; unsupported combinations raise ``ValueError``.

    ``state_refs``, when given, must have the same length as ``candidates``. Further keywords are
    forwarded to :meth:`ResidualEngine._compute_entry` (``law_scale_mode``, ``state_units``,
    ``implied_metric`` / ``implied_percentile`` / ``implied_noise_normalization``, ``regions``,
    and so on). Explicit implied-scoring kwargs take precedence over ``engine.constants`` (see
    :func:`moju.monitor.implied_scoring.resolve_implied_scoring_options`).
    Set ``return_residuals=True`` to attach each candidate's residual dict under ``"residuals"``.
    """
    if "implied_metric" in compute_kwargs or "implied_percentile" in compute_kwargs or (
        "implied_noise_normalization" in compute_kwargs
    ):
        raise TypeError(
            "pass implied_metric / implied_percentile / implied_noise_normalization as "
            "explicit keyword arguments to evaluate(...), not via **compute_kwargs"
        )
    for banned in ("regions", "region_names", "region_min_points", "evaluate_debug_loop"):
        if banned in compute_kwargs:
            raise TypeError(
                f"pass {banned} as an explicit keyword argument to evaluate(...), "
                "not via **compute_kwargs"
            )
    scoring_kwargs = {
        "implied_metric": implied_metric,
        "implied_percentile": implied_percentile,
        "implied_noise_normalization": implied_noise_normalization,
        "regions": regions,
        "region_names": region_names,
        "region_min_points": region_min_points,
    }
    from moju.monitor.implied_scoring import (
        is_default_implied_scoring,
        resolve_implied_scoring_options,
    )

    resolved_scoring = resolve_implied_scoring_options(
        constants=engine.constants,
        engine_defaults={
            "implied_metric": engine.implied_metric,
            "implied_percentile": engine.implied_percentile,
            "implied_noise_normalization": engine.implied_noise_normalization,
        },
        implied_metric=implied_metric,
        implied_percentile=implied_percentile,
        implied_noise_normalization=implied_noise_normalization,
    )
    eff_regions = engine.regions if regions is None else regions
    optin = not is_default_implied_scoring(resolved_scoring)
    # Path B / fill_law_fd is loop-only today (with or without regions). Regions + Path B
    # raises unless evaluate_debug_loop=True; see MIGRATION_2.2_to_2.3.md.
    n = len(candidates)
    if state_refs is None:
        refs: Sequence[Optional[Mapping[str, Any]]] = (None,) * n
    else:
        if len(state_refs) != n:
            raise ValueError(
                f"state_refs length {len(state_refs)} does not match candidates length {n}"
            )
        refs = state_refs
    fd_fill = bool(compute_kwargs.get("auto_path_b_derivatives") or compute_kwargs.get("fill_law_fd"))
    use_debug_loop = bool(evaluate_debug_loop)
    if eff_regions is not None and fd_fill and not use_debug_loop:
        raise RuntimeError(
            "evaluate(..., regions=...) cannot combine Path B / fill_law_fd with the "
            "batched region path (Path B evaluate is loop-only regardless of regions). "
            "Omit derivative fill, or pass evaluate_debug_loop=True."
        )
    if not fd_fill and not use_debug_loop:
        from moju.monitor.evaluate_batch import evaluate_batched

        require_batch = (eff_regions is not None) or optin
        batched = evaluate_batched(
            engine,
            candidates,
            refs,
            run_mode=run_mode,
            r_ref=r_ref,
            return_residuals=return_residuals,
            regions=eff_regions,
            region_names=region_names if regions is not None else (
                engine.region_names if eff_regions is not None else None
            ),
            region_min_points=region_min_points,
            implied_metric=implied_metric,
            implied_percentile=implied_percentile,
            implied_noise_normalization=implied_noise_normalization,
            require_batch=require_batch,
            nonfinite_policy=nonfinite_policy,
            eval_mask_label=eval_mask_label,
        )
        if batched is not None:
            for report in batched:
                report["execution"] = "batched"
            return batched
        if require_batch:
            raise RuntimeError(
                "evaluate requires the batched jit/vmap path for regions and/or "
                "opt-in implied scoring (percentile / noise normalization)"
            )
    reports: List[Dict[str, Any]] = []
    for i, (state, ref) in enumerate(zip(candidates, refs)):
        residuals, entry = engine._compute_entry(
            state,
            ref,
            run_mode=run_mode,
            **scoring_kwargs,
            **compute_kwargs,
        )
        entry["index"] = i
        report = audit(
            [entry],
            r_ref=r_ref,
            last_residual_dict=residuals if return_residuals else residuals,
            nonfinite_policy=nonfinite_policy,
            eval_mask_label=eval_mask_label,
            profile=getattr(engine, "profile", None),
        )
        if return_residuals:
            report["residuals"] = residuals
        report["execution"] = "loop"
        reports.append(report)
    return reports


def list_constitutive_models():
    from moju.monitor.closure_registry import list_models
    return list_models()


def list_scaling_closure_ids():
    """Registered **Groups.*** names (same as :func:`moju.monitor.closure_registry.list_groups`)."""
    from moju.monitor.closure_registry import list_groups

    return list_groups()
