"""
Opt-in boundary-condition and initial-condition audits (Moju 2.8.0 / #75).

Categories ``boundary_conditions`` / ``initial_conditions`` appear only when
specs are provided. Defaults leave overall admissibility unchanged.

Residuals are **worst-point** |r| on the declared segment / IC slice, scored
against a noise-aware floor

    E_floor = max(ε_ref, E_noise)

with extreme-value correction E_noise = σ̂·c(N), c(N)=√(2 ln N) (and stencil /
√2 factors for Neumann / periodic). Flat keys follow the plan:

- ``boundary_conditions/<segment>/<kind>``
- ``initial_conditions/<state_key>``
"""

from __future__ import annotations

import math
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

EPS_REF_DEFAULT = 1.0e-2
# High R_norm cut under score=1/(1+R_norm); maps characteristic EV noise to High edge.
R_HIGH = 0.1
DEFAULT_NOISE_ESTIMATE = "spectral_tail"

_KNOWN_FAILURE_TYPES = frozenset(
    {
        FAILURE_DIRICHLET,
        FAILURE_NEUMANN,
        FAILURE_PERIODIC,
        FAILURE_NOSLIP,
        FAILURE_IC,
    }
)

# Per-key scoring scale sidecar (flat residual key → E_floor). Consumed by auditor.
_BC_IC_SCALES: Dict[str, float] = {}


def get_bc_ic_scale(flat_key: str) -> Optional[float]:
    """Return noise-aware E_floor for a flattened BC/IC residual key, if known."""
    return _BC_IC_SCALES.get(str(flat_key))


def clear_bc_ic_scales() -> None:
    _BC_IC_SCALES.clear()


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
        m = jnp.asarray(segment["mask"], dtype=bool)
        # Opt-in multi-body / curved walls: allow a spatial (y, x) mask against a
        # leading-time field (t, y, x) by broadcasting along leading axes.
        if m.shape == shape:
            return m
        if m.ndim <= len(shape) and shape[-m.ndim :] == m.shape:
            lead = len(shape) - m.ndim
            return jnp.broadcast_to(m.reshape((1,) * lead + m.shape), shape)
        raise ValueError(
            f"segment mask shape {tuple(m.shape)} incompatible with field shape {tuple(shape)}"
        )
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


def _onesided_stencil_l2() -> float:
    """√(Σ c_k²) for face one-sided ∂n: (u_interior − u_face)/h → coeffs ±1."""
    return math.sqrt(2.0)


def _ev_correction(n_samples: int, alpha: float = 0.05) -> float:
    """
    Extreme-value factor for worst-point scoring.

    Uses max(√(2 ln N), √(2 ln(2N/α))) with α=0.05: the second term is the
    approximate two-sided max quantile so P(max |Z_i| > c) ≈ α. For N=1, c=1.
    """
    n = max(int(n_samples), 1)
    if n <= 1:
        return 1.0
    c_mean = math.sqrt(2.0 * math.log(float(n)))
    c_q = math.sqrt(2.0 * math.log(max(2.0 * float(n) / float(alpha), math.e)))
    return float(max(c_mean, c_q))


def _estimate_sigma(samples: np.ndarray, method: str = DEFAULT_NOISE_ESTIMATE) -> Tuple[float, str]:
    """
    Noise scale on a 1D sample strip.

    Uses the conservation estimator family, then takes max with the sample std of
    the mean-removed series so short faces (N≪16, level-residual fallback) do not
    under-shoot white noise and leave the EV floor below the High cut.
    """
    from moju.monitor.conservation import estimate_noise_term

    s = np.asarray(samples, dtype=float).reshape(-1)
    if s.size < 2:
        return 0.0, "empty"
    sig_est, prov = estimate_noise_term(s[:, None], np.ones((s.size, 1), dtype=bool), method)
    sig_std = float(np.std(s - np.mean(s)))
    if sig_std > float(sig_est):
        return sig_std, f"{prov}+sample_std"
    return float(sig_est), prov


def _field_grad_last_axis(
    work: jnp.ndarray,
    state: Mapping[str, Any],
    state_key: str,
    hx: float,
) -> Tuple[jnp.ndarray, bool]:
    """Prefer supplied ``*_x`` / ``*_grad``; otherwise finite-difference. Returns (grad, supplied)."""
    for cand in (f"{state_key}_x", f"{state_key}_grad"):
        if cand in state:
            g = _as_array(state[cand])
            if g.ndim == work.ndim + 1 and g.shape[-1] in (1, 2, 3):
                g = g[..., 0]
            if g.shape == work.shape:
                return g, True
            if g.shape == work.shape + (1,):
                return g[..., 0], True
    if hx <= 0.0:
        raise ValueError("Neumann BC requires constants['hx'], state['x'], or a supplied gradient")
    return _spatial_grad_last_axis(work, hx), False


def _compact_on_mask(resid_full: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Return residual values on the True mask entries (1-D)."""
    return jnp.ravel(resid_full)[jnp.ravel(mask)]


def _value_noise_floor(samples: np.ndarray, *, periodic_two_face: bool = False) -> Dict[str, float]:
    n = int(np.asarray(samples).size)
    sig, method = _estimate_sigma(samples)
    c_n = _ev_correction(n)
    e = float(sig) * c_n
    if periodic_two_face:
        e *= math.sqrt(2.0)
    return {
        "E_noise": e,
        "sigma": float(sig),
        "n_samples": float(n),
        "ev_correction": c_n,
        "noise_method": method,  # type: ignore[dict-item]
    }


def _neumann_noise_floor(
    work: jnp.ndarray,
    mask: jnp.ndarray,
    state: Mapping[str, Any],
    state_key: str,
    hx: float,
    supplied_grad: bool,
    gu: jnp.ndarray,
) -> Dict[str, Any]:
    c_n = _ev_correction(int(np.asarray(_compact_on_mask(work, mask)).size))
    if supplied_grad:
        samples = np.asarray(_compact_on_mask(gu, mask), dtype=float)
        sig, method = _estimate_sigma(samples)
        e = float(sig) * c_n
        return {
            "E_noise": e,
            "sigma": float(sig),
            "n_samples": float(samples.size),
            "ev_correction": c_n,
            "noise_method": method,
            "grad_source": "supplied",
        }
    # FD from u: σ on face strip of u, then stencil propagation
    samples = np.asarray(_compact_on_mask(work, mask), dtype=float)
    # Use a thin interior strip for σ_u when the face alone is short
    if work.ndim >= 1:
        # pool a few near-face columns for a stabler σ
        if str(mask.shape) and work.shape[-1] >= 3:
            # left or right: take 3-point band
            band = np.asarray(work[..., :3] if bool(np.asarray(mask)[..., 0].any()) else work[..., -3:])
            samples = band.reshape(-1)
    sig, method = _estimate_sigma(samples)
    e = float(sig) * (_onesided_stencil_l2() / max(float(hx), 1e-30)) * c_n
    return {
        "E_noise": e,
        "sigma": float(sig),
        "n_samples": float(np.asarray(_compact_on_mask(work, mask)).size),
        "ev_correction": c_n,
        "noise_method": method,
        "grad_source": "fd",
    }


def evaluate_boundary_specs(
    state: Mapping[str, Any],
    specs: Sequence[BoundarySpec],
    constants: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[Dict[str, Any]]]:
    """
    Return residual map under category keys and violation location records.

    Each residual is the worst-point |r| on the segment (length-1 array), to be
    scored with scale_k = E_floor = max(ε_ref, E_noise).
    """
    constants = dict(constants or {})
    eps_ref = float(constants.get("bc_eps_ref", EPS_REF_DEFAULT))
    noise_method = str(constants.get("bc_noise_estimate", DEFAULT_NOISE_ESTIMATE))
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
        floor_meta: Dict[str, Any] = {}
        supplied = False

        if kind == "dirichlet":
            mask = _segment_mask(work, spec.segment)
            resid_full = jnp.where(mask, work - val, 0.0)
            ftype = FAILURE_DIRICHLET
            compact = _compact_on_mask(resid_full, mask)
            sig, method = _estimate_sigma(np.asarray(compact), noise_method)
            c_n = _ev_correction(int(np.asarray(compact).size))
            floor_meta = {
                "E_noise": float(sig) * c_n,
                "sigma": float(sig),
                "n_samples": float(np.asarray(compact).size),
                "ev_correction": c_n,
                "noise_method": method,
            }
        elif kind == "neumann":
            gu, supplied = _field_grad_last_axis(work, state, key, hx)
            nsign = -1.0 if str(seg_name).lower() in ("left", "x0", "west") else 1.0
            mask = _segment_mask(work, spec.segment)
            resid_full = jnp.where(mask, nsign * gu - val, 0.0)
            ftype = FAILURE_NEUMANN
            compact = _compact_on_mask(resid_full, mask)
            floor_meta = _neumann_noise_floor(work, mask, state, key, hx, supplied, gu)
        elif kind == "periodic":
            left = work[..., 0]
            right = work[..., -1]
            resid_full = jnp.zeros_like(work).at[..., 0].set(left - right)
            ftype = FAILURE_PERIODIC
            mask = _segment_mask(work, "left")
            flat_tail = f"{seg_name}/periodic" if seg_name not in ("left", "x0", "west") else "periodic/faces"
            if spec.name:
                flat_tail = spec.name
            compact = _compact_on_mask(resid_full, mask)
            # σ̂ on the face-difference series (already combines two faces).
            # For independent faces this is ≈ √2 σ_face; for pink/spatially
            # correlated noise it captures the true mismatch scale without
            # under-shooting from a single-face estimate.
            diff = np.asarray(left - right, dtype=float)
            sig_d, method = _estimate_sigma(diff, noise_method)
            n = int(diff.size)
            c_n = _ev_correction(n)
            e = float(sig_d) * c_n
            floor_meta = {
                "E_noise": e,
                "sigma": float(sig_d),
                "n_samples": float(n),
                "ev_correction": c_n,
                "noise_method": method,
                "periodic_noise": "face_difference",
            }
        elif kind in ("noslip", "no_slip", "no-slip"):
            mask = _segment_mask(work, spec.segment)
            resid_full = jnp.where(mask, work - val, 0.0)
            ftype = FAILURE_NOSLIP
            compact = _compact_on_mask(resid_full, mask)
            sig, method = _estimate_sigma(np.asarray(compact), noise_method)
            c_n = _ev_correction(int(np.asarray(compact).size))
            floor_meta = {
                "E_noise": float(sig) * c_n,
                "sigma": float(sig),
                "n_samples": float(np.asarray(compact).size),
                "ev_correction": c_n,
                "noise_method": method,
            }
        else:
            raise ValueError(f"unsupported BoundarySpec.kind {spec.kind!r}")

        if spec.name:
            flat_tail = str(spec.name)

        r_abs = jnp.abs(compact)
        peak = float(jnp.max(r_abs)) if compact.size else 0.0
        peak_idx = int(jnp.argmax(r_abs)) if compact.size else 0
        e_noise = float(floor_meta.get("E_noise", 0.0))
        # scale_k = max(ε_ref, E_noise/R★) so EV characteristic peak sits at High edge
        e_floor = float(max(eps_ref, e_noise / R_HIGH, 1.0e-30))
        ratio = float(peak / e_floor)

        # Worst-point residual for scoring: scale_k = E_floor → R_norm = peak/E_floor
        out[flat_tail] = jnp.asarray([peak], dtype=float)
        full_key = f"boundary_conditions/{flat_tail}"
        _BC_IC_SCALES[full_key] = e_floor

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
                "r_norm": ratio,
                "score": None,
                "category": "boundary_conditions",
                "peak_abs": peak,
                "error_floor": e_floor,
                "floor_noise": e_noise,
                "eps_ref": eps_ref,
                "n_samples": int(floor_meta.get("n_samples", compact.size)),
                "ev_correction": float(floor_meta.get("ev_correction", 1.0)),
                "noise_method": floor_meta.get("noise_method"),
                "grad_source": floor_meta.get("grad_source"),
                "residual_key": full_key,
            }
        )
    return out, locations


def evaluate_ic_specs(
    state: Mapping[str, Any],
    specs: Sequence[InitialConditionSpec],
    constants: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[Dict[str, Any]]]:
    constants = dict(constants or {})
    eps_ref = float(constants.get("bc_eps_ref", EPS_REF_DEFAULT))
    noise_method = str(constants.get("bc_noise_estimate", DEFAULT_NOISE_ESTIMATE))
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
        r_abs = jnp.abs(resid)
        peak = float(jnp.max(r_abs)) if resid.size else 0.0
        peak_idx = int(jnp.argmax(r_abs)) if resid.size else 0
        sig, method = _estimate_sigma(np.asarray(resid), noise_method)
        c_n = _ev_correction(int(resid.size))
        e_noise = float(sig) * c_n
        e_floor = float(max(eps_ref, e_noise / R_HIGH, 1.0e-30))
        ratio = float(peak / e_floor)
        out[flat_tail] = jnp.asarray([peak], dtype=float)
        full_key = f"initial_conditions/{flat_tail}"
        _BC_IC_SCALES[full_key] = e_floor
        locations.append(
            {
                "failure_type": FAILURE_IC,
                "segment": None,
                "time": float(spec.t0) if spec.t0 is not None else t_idx,
                "index_or_bbox": [peak_idx],
                "r_norm": ratio,
                "score": None,
                "category": "initial_conditions",
                "peak_abs": peak,
                "error_floor": e_floor,
                "floor_noise": e_noise,
                "eps_ref": eps_ref,
                "n_samples": int(resid.size),
                "ev_correction": c_n,
                "noise_method": method,
                "residual_key": full_key,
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
    clear_bc_ic_scales()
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
    "EPS_REF_DEFAULT",
    "evaluate_boundary_specs",
    "evaluate_ic_specs",
    "attach_boundary_ic_residuals",
    "enrich_violation_locations",
    "get_bc_ic_scale",
    "clear_bc_ic_scales",
]
