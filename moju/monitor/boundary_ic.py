"""
Opt-in boundary-condition and initial-condition audits (Moju 2.7.0 item 2).

Categories ``boundary_conditions`` / ``initial_conditions`` appear only when
specs are provided. Defaults leave overall admissibility unchanged.

Residuals are stored on the declared segment / initial slice only (compact),
so RMS / R_norm are not diluted by interior zeros. Flat keys follow the plan:

- ``boundary_conditions/<segment>/<kind>``
- ``initial_conditions/<state_key>``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import jax.numpy as jnp
import numpy as np

ArrayLike = Any
ValueOrFn = Union[ArrayLike, Callable[..., ArrayLike]]

FAILURE_DIRICHLET = "bc_dirichlet"
FAILURE_NEUMANN = "bc_neumann"
FAILURE_PERIODIC = "bc_periodic"
FAILURE_NOSLIP = "bc_noslip"
FAILURE_IC = "ic_match"

_KNOWN_FAILURE_TYPES = frozenset(
    {
        FAILURE_DIRICHLET,
        FAILURE_NEUMANN,
        FAILURE_PERIODIC,
        FAILURE_NOSLIP,
        FAILURE_IC,
    }
)


@dataclass
class BoundarySpec:
    kind: str  # dirichlet|neumann|periodic|noslip
    segment: Union[str, Mapping[str, Any]]
    value: ValueOrFn
    state_key: str = "u"
    name: Optional[str] = None


@dataclass
class InitialConditionSpec:
    state_key: str
    value: ValueOrFn
    t0: Optional[float] = None
    name: Optional[str] = None


def _as_array(v: Any) -> jnp.ndarray:
    return jnp.asarray(v)


def _resolve_value(value: ValueOrFn, state: Mapping[str, Any], constants: Mapping[str, Any]) -> jnp.ndarray:
    if callable(value):
        try:
            return _as_array(value(state, constants))
        except TypeError:
            return _as_array(value(state))
    return _as_array(value)


def _segment_name(segment: Union[str, Mapping[str, Any]], i: int = 0) -> str:
    if isinstance(segment, Mapping):
        return str(segment.get("name", f"seg{i}"))
    return str(segment)


def _segment_mask(field: jnp.ndarray, segment: Union[str, Mapping[str, Any]]) -> jnp.ndarray:
    """Boolean mask over ``field`` for a named or explicit segment."""
    shape = field.shape
    if isinstance(segment, Mapping) and "mask" in segment:
        return jnp.asarray(segment["mask"], dtype=bool)
    name = str(segment).lower() if not isinstance(segment, Mapping) else str(segment.get("name", "")).lower()
    if field.ndim == 1:
        n = shape[0]
        if name in ("left", "x0", "west"):
            m = jnp.zeros((n,), dtype=bool).at[0].set(True)
        elif name in ("right", "x1", "east"):
            m = jnp.zeros((n,), dtype=bool).at[-1].set(True)
        else:
            raise ValueError(f"unknown 1D segment {segment!r}")
        return m
    if field.ndim >= 2:
        nx = shape[-1]
        m = jnp.zeros(shape, dtype=bool)
        if name in ("left", "x0", "west"):
            m = m.at[..., 0].set(True)
        elif name in ("right", "x1", "east"):
            m = m.at[..., -1].set(True)
        elif name in ("bottom", "y0", "south") and field.ndim >= 2:
            m = m.at[..., 0, :].set(True) if field.ndim > 2 else m.at[0, :].set(True)
        elif name in ("top", "y1", "north") and field.ndim >= 2:
            m = m.at[..., -1, :].set(True) if field.ndim > 2 else m.at[-1, :].set(True)
        else:
            raise ValueError(f"unknown segment {segment!r}")
        return m
    raise ValueError(f"unsupported field rank {field.ndim}")


def _spatial_grad_last_axis(u: jnp.ndarray, hx: float) -> jnp.ndarray:
    """Central / one-sided difference along the last axis."""
    u = jnp.asarray(u)
    du = jnp.zeros_like(u)
    du = du.at[..., 1:-1].set((u[..., 2:] - u[..., :-2]) / (2.0 * hx))
    du = du.at[..., 0].set((u[..., 1] - u[..., 0]) / hx)
    du = du.at[..., -1].set((u[..., -1] - u[..., -2]) / hx)
    return du


def _field_grad_last_axis(
    work: jnp.ndarray,
    state: Mapping[str, Any],
    state_key: str,
    hx: float,
) -> jnp.ndarray:
    """Prefer supplied ``*_x`` / ``*_grad``; otherwise finite-difference."""
    for cand in (f"{state_key}_x", f"{state_key}_grad"):
        if cand in state:
            g = _as_array(state[cand])
            if g.ndim == work.ndim + 1 and g.shape[-1] in (1, 2, 3):
                g = g[..., 0]
            if g.shape == work.shape:
                return g
            # Allow grad stored without trailing singleton
            if g.shape == work.shape + (1,):
                return g[..., 0]
    if hx <= 0.0:
        raise ValueError("Neumann BC requires constants['hx'], state['x'], or a supplied gradient")
    return _spatial_grad_last_axis(work, hx)


def _compact_on_mask(resid_full: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Return residual values on the True mask entries (1-D)."""
    return jnp.ravel(resid_full)[jnp.ravel(mask)]


def evaluate_boundary_specs(
    state: Mapping[str, Any],
    specs: Sequence[BoundarySpec],
    constants: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[Dict[str, Any]]]:
    """
    Return residual map under category keys and violation location records.

    Residuals are raw field-unit differences on the declared segment only.
    """
    constants = dict(constants or {})
    out: Dict[str, jnp.ndarray] = {}
    locations: List[Dict[str, Any]] = []
    hx = float(constants.get("hx", 0.0) or 0.0)
    if hx <= 0.0 and "x" in state:
        x = np.asarray(state["x"]).reshape(-1)
        if x.size >= 2:
            hx = float(np.abs(x[1] - x[0]))

    for i, spec in enumerate(specs):
        kind = str(spec.kind).strip().lower()
        key = str(spec.state_key)
        if key not in state:
            raise KeyError(f"BoundarySpec state_key {key!r} missing from state")
        field = _as_array(state[key])
        work = field[..., 0] if field.ndim >= 2 and field.shape[-1] == 1 else field
        seg_name = _segment_name(spec.segment, i)
        kind_token = "noslip" if kind in ("noslip", "no_slip", "no-slip") else kind
        flat_tail = f"{seg_name}/{kind_token}"
        val = _resolve_value(spec.value, state, constants)

        if kind == "dirichlet":
            mask = _segment_mask(work, spec.segment)
            resid_full = jnp.where(mask, work - val, 0.0)
            ftype = FAILURE_DIRICHLET
        elif kind == "neumann":
            gu = _field_grad_last_axis(work, state, key, hx)
            nsign = -1.0 if str(seg_name).lower() in ("left", "x0", "west") else 1.0
            mask = _segment_mask(work, spec.segment)
            resid_full = jnp.where(mask, nsign * gu - val, 0.0)
            ftype = FAILURE_NEUMANN
        elif kind == "periodic":
            left = work[..., 0]
            right = work[..., -1]
            resid_full = jnp.zeros_like(work).at[..., 0].set(left - right)
            ftype = FAILURE_PERIODIC
            mask = _segment_mask(work, "left")
            flat_tail = f"{seg_name}/periodic" if seg_name not in ("left", "x0", "west") else "periodic/faces"
            if spec.name:
                flat_tail = spec.name
        elif kind in ("noslip", "no_slip", "no-slip"):
            mask = _segment_mask(work, spec.segment)
            resid_full = jnp.where(mask, work - val, 0.0)
            ftype = FAILURE_NOSLIP
        else:
            raise ValueError(f"unsupported BoundarySpec.kind {spec.kind!r}")

        if spec.name:
            flat_tail = str(spec.name)
        resid = _compact_on_mask(resid_full, mask)
        out[flat_tail] = resid
        r_abs = jnp.abs(resid)
        peak = float(jnp.max(r_abs)) if resid.size else 0.0
        peak_idx = int(jnp.argmax(r_abs)) if resid.size else 0
        # Map compact index back to a representative full-field index when possible
        full_idx = jnp.ravel(jnp.arange(mask.size).reshape(mask.shape))[jnp.ravel(mask)]
        if full_idx.size:
            lin = int(full_idx[peak_idx])
            idx = list(np.unravel_index(lin, mask.shape))
        else:
            idx = [peak_idx]
        locations.append(
            {
                "failure_type": ftype,
                "segment": seg_name,
                "time": None,
                "index_or_bbox": [int(v) for v in idx],
                "r_norm": peak,
                "score": None,
                "category": "boundary_conditions",
                "peak_abs": peak,
                "residual_key": f"boundary_conditions/{flat_tail}",
            }
        )
    return out, locations


def evaluate_ic_specs(
    state: Mapping[str, Any],
    specs: Sequence[InitialConditionSpec],
    constants: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[Dict[str, Any]]]:
    constants = dict(constants or {})
    out: Dict[str, jnp.ndarray] = {}
    locations: List[Dict[str, Any]] = []
    for i, spec in enumerate(specs):
        key = str(spec.state_key)
        if key not in state:
            raise KeyError(f"InitialConditionSpec state_key {key!r} missing from state")
        field = _as_array(state[key])
        work = field[..., 0] if field.ndim >= 2 and field.shape[-1] == 1 else field
        val = _resolve_value(spec.value, state, constants)
        if work.ndim >= 2:
            slice0 = work[0, ...]
            target = val[0, ...] if jnp.shape(val) == work.shape else val
            resid = jnp.ravel(slice0 - target)
            t_idx = 0
        else:
            resid = jnp.ravel(work - val)
            t_idx = None
        flat_tail = spec.name or key
        out[flat_tail] = resid
        r_abs = jnp.abs(resid)
        peak = float(jnp.max(r_abs)) if resid.size else 0.0
        peak_idx = int(jnp.argmax(r_abs)) if resid.size else 0
        locations.append(
            {
                "failure_type": FAILURE_IC,
                "segment": None,
                "time": float(spec.t0) if spec.t0 is not None else t_idx,
                "index_or_bbox": [peak_idx],
                "r_norm": peak,
                "score": None,
                "category": "initial_conditions",
                "peak_abs": peak,
                "residual_key": f"initial_conditions/{flat_tail}",
            }
        )
    return out, locations


def attach_boundary_ic_residuals(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    boundary_specs: Optional[Sequence[Any]] = None,
    initial_condition_specs: Optional[Sequence[Any]] = None,
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Mutate ``residuals`` with BC/IC categories; return violation location list."""
    locations: List[Dict[str, Any]] = []
    bspecs = [_coerce_boundary(s) for s in (boundary_specs or [])]
    ispecs = [_coerce_ic(s) for s in (initial_condition_specs or [])]
    if bspecs:
        bmap, blocs = evaluate_boundary_specs(state, bspecs, constants)
        if bmap:
            residuals["boundary_conditions"] = bmap
            locations.extend(blocs)
    if ispecs:
        imap, ilocs = evaluate_ic_specs(state, ispecs, constants)
        if imap:
            residuals["initial_conditions"] = imap
            locations.extend(ilocs)
    return locations


def enrich_violation_locations(
    locations: Sequence[Mapping[str, Any]],
    per_key_report: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Fill ``r_norm`` / ``score`` from audit per-key rows; keep taxonomy labels."""
    out: List[Dict[str, Any]] = []
    for loc in locations:
        row = dict(loc)
        rk = str(row.get("residual_key") or "")
        rep = per_key_report.get(rk) if rk else None
        if isinstance(rep, Mapping):
            if rep.get("r_norm") is not None:
                try:
                    row["r_norm"] = float(rep["r_norm"])
                except (TypeError, ValueError):
                    pass
            if rep.get("admissibility_score") is not None:
                try:
                    row["score"] = float(rep["admissibility_score"])
                except (TypeError, ValueError):
                    pass
            row["admissibility_level"] = rep.get("admissibility_level")
        out.append(row)
    return out


def _coerce_boundary(spec: Any) -> BoundarySpec:
    if isinstance(spec, BoundarySpec):
        return spec
    if isinstance(spec, Mapping):
        return BoundarySpec(
            kind=str(spec["kind"]),
            segment=spec["segment"],
            value=spec["value"],
            state_key=str(spec.get("state_key", "u")),
            name=spec.get("name"),
        )
    raise TypeError(f"unsupported BoundarySpec: {type(spec).__name__}")


def _coerce_ic(spec: Any) -> InitialConditionSpec:
    if isinstance(spec, InitialConditionSpec):
        return spec
    if isinstance(spec, Mapping):
        return InitialConditionSpec(
            state_key=str(spec["state_key"]),
            value=spec["value"],
            t0=spec.get("t0"),
            name=spec.get("name"),
        )
    raise TypeError(f"unsupported InitialConditionSpec: {type(spec).__name__}")


__all__ = [
    "BoundarySpec",
    "InitialConditionSpec",
    "FAILURE_DIRICHLET",
    "FAILURE_NEUMANN",
    "FAILURE_PERIODIC",
    "FAILURE_NOSLIP",
    "FAILURE_IC",
    "evaluate_boundary_specs",
    "evaluate_ic_specs",
    "attach_boundary_ic_residuals",
    "enrich_violation_locations",
]
