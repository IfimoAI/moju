"""
TorchResidualEngine — full-parity PyTorch wrapper for Moju's physics audit.

Provides the same interface as :class:`moju.monitor.ResidualEngine` but
accepts and returns ``torch.Tensor`` values with full autograd compatibility.

Training path (differentiable):
- ``dimensional_to_nd_torch`` — nondimensionalisation
- ``apply_derived_state_chain_torch`` — intermediate quantities (alpha, Pe, …)
- user-supplied callables (user_fns)
- ``Groups.*`` wrapped via ``wrap_law_torch`` — group inference (Re, Pr, …)
- Path-B FD fill via ``fill_path_b_derivatives_torch``
- ``Laws.*`` wrapped via ``wrap_law_torch`` — physics residuals
- Constitutive audits (Models.* + torch balance fns)
- ``build_loss_torch`` — R_eff loss identical to JAX ``build_loss``

Eval path (no grad needed):
- ``audit()`` — delegates to JAX ``ResidualEngine`` + ``moju.monitor.audit``
- ``visualize()`` — delegates to ``moju.monitor.visualize``

Device placement: native torch steps follow the tensor device. JAX steps go
through ``wrap_law_torch``, which keeps a CUDA tensor on that GPU when JAX has
a matching device (a CUDA jaxlib such as ``jax[cuda12]``) and otherwise copies
to CPU for the call.
"""
from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from moju.piratio.laws import Laws
from moju.piratio.groups import Groups
from moju.piratio.models import Models
from moju.piratio.nondim import NondimScales
from moju.monitor.auditor import _get_fn
from moju.monitor.closure_registry import MODEL_FNS, get_group_fn
from moju.monitor.types import BoundCheck, specs_to_engine_dicts
from moju.monitor.law_group_inference import (
    group_parameter_names,
    implied_group_specs_for_laws,
)
from moju.torch_interop import wrap_law_torch
from moju.torch._nondim import dimensional_to_nd_torch, nd_to_dimensional_torch
from moju.torch._derived import apply_derived_state_chain_torch
from moju.torch._r_eff import r_eff_scalar_torch, build_loss_torch
from moju.torch._path_b import fill_path_b_derivatives_torch
from moju.torch._closure import (
    compute_implied_delta_torch,
    compute_implied_delta_torch_with_debug,
    compute_ref_delta_torch,
    _to_tensor,
)
from moju.torch._implied_diagnostics import merge_law_implied_audit_specs_torch


def _positional_param_names(fn: Any) -> List[str]:
    sig = inspect.signature(fn)
    return [
        p.name
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]




def _device_of(state: Dict[str, Any]) -> Optional[torch.device]:
    for v in state.values():
        if isinstance(v, torch.Tensor):
            return v.device
    return None


def _restore_device(state: Dict[str, Any], device: Optional[torch.device]) -> Dict[str, Any]:
    if device is None:
        return state
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in state.items()
    }


class TorchResidualEngine:
    """
    Full-parity PyTorch wrapper for Moju's physics residual engine.

    Parameters
    ----------
    laws:
        List of law spec dicts, e.g. ``[{"name": "momentum_navier_stokes"}]``.
        Follows the same format as :class:`moju.monitor.ResidualEngine`.
    constants:
        Scalar constants merged into every law / group / model call
        (e.g. ``{"re": 1000.0, "L": 0.1}``).
    scales:
        :class:`~moju.piratio.NondimScales` instance used by
        ``apply_nondim=True`` and automatically populated ``derived_state_chain``
        steps when they reference scale quantities.
    constitutive_audit:
        Additional user-supplied constitutive audit specs.  Law-linked implied
        rows are auto-prepended when ``law_implied_audits=True``.
    derived_state_chain:
        List of JSON DSL steps ``{"output_key": str, "expr": dict}`` that
        compute intermediate quantities before law evaluation.
    user_fns:
        Dict of ``key -> callable`` for state quantities computed by the user
        (e.g. ``{"k": lambda T: k0 * T**0.5}``). Callables are called with
        current torch tensor values for their parameter names.
    law_implied_audits:
        Auto-prepend implied constitutive audit rows for supported laws
        (default ``True``).
    path_b_fill:
        Auto-fill missing spatial derivatives before law evaluation (default ``False``).
        Use ``path_b_diff_method=\"spectral\"`` with ``path_b_periodic=True`` for FFT spatial fill.
    best_effort:
        If ``True`` (default), skip laws / audits whose required state keys
        are missing.  If ``False``, raise ``KeyError`` on any missing key.

    Examples
    --------
    >>> from moju.torch import TorchResidualEngine
    >>> from moju.piratio import NondimScales
    >>> scales = NondimScales(L_ref=0.1, U_ref=1.0, rho_ref=1000.0)
    >>> engine = TorchResidualEngine(
    ...     laws=[{"name": "momentum_navier_stokes"}],
    ...     constants={"re": 1000.0},
    ...     scales=scales,
    ... )
    >>> loss = engine.training_loss(state_phys, apply_nondim=True)
    >>> loss.backward()
    """

    def __init__(
        self,
        laws: List[Dict[str, Any]],
        *,
        constants: Optional[Dict[str, Any]] = None,
        scales: Optional[NondimScales] = None,
        constitutive_audit: Optional[List[Dict[str, Any]]] = None,
        derived_state_chain: Optional[List[Dict[str, Any]]] = None,
        user_fns: Optional[Dict[str, Callable[..., Any]]] = None,
        law_implied_audits: bool = True,
        implied_error_estimates: bool = False,
        path_b_fill: bool = False,
        path_b_diff_method: str = "fd",
        path_b_periodic: bool = False,
        path_b_fd_order: Any = 4,
        path_b_fd_order_time: Any = 4,
        best_effort: bool = True,
        law_scale_mode: str = "auto",
        state_units: str = "nondimensional",
        nondim_scales_overrides: Optional[Dict[str, Any]] = None,
        bound_checks: Optional[Sequence[Any]] = None,
        constitutive_custom: Optional[Sequence[Any]] = None,
        derivatives: str = "auto",
        implied_metric: Optional[str] = None,
        implied_percentile: Optional[float] = None,
        implied_noise_normalization: Optional[bool] = None,
        regions: Any = None,
        region_names: Optional[Dict[Any, str]] = None,
        region_min_points: Optional[int] = None,
    ) -> None:
        if derivatives not in ("auto", "supplied_only"):
            raise ValueError(f"derivatives must be 'auto' or 'supplied_only', got {derivatives!r}")
        self._derivatives = derivatives
        self._implied_metric = implied_metric
        self._implied_percentile = implied_percentile
        self._implied_noise_normalization = implied_noise_normalization
        self._regions = regions
        self._region_names = dict(region_names) if region_names is not None else None
        self._region_min_points = region_min_points
        from moju.registry import resolve_law_specs

        self._laws_spec: List[Dict[str, Any]] = resolve_law_specs(specs_to_engine_dicts(laws))
        self._bound_checks: List[BoundCheck] = [BoundCheck.coerce(b) for b in (bound_checks or [])]
        _bnames = [b.name for b in self._bound_checks]
        if len(set(_bnames)) != len(_bnames):
            raise ValueError(f"bound check names must be unique, got {_bnames}")
        self._constitutive_custom: List[Dict[str, Any]] = specs_to_engine_dicts(constitutive_custom)
        self._user_constitutive_audit: List[Dict[str, Any]] = specs_to_engine_dicts(constitutive_audit)
        self._constants: Dict[str, Any] = dict(constants or {})
        self._scales = scales
        self._law_scale_mode = law_scale_mode
        self._state_units = state_units
        self._nondim_scales_overrides = dict(nondim_scales_overrides or {})
        self._derived_state_chain: List[Dict[str, Any]] = list(derived_state_chain or [])
        self._user_fns: Dict[str, Callable[..., Any]] = dict(user_fns or {})
        self._path_b_fill = path_b_fill
        self._path_b_diff_method = str(path_b_diff_method)
        self._path_b_periodic = bool(path_b_periodic)
        self._path_b_fd_order = path_b_fd_order
        self._path_b_fd_order_time = path_b_fd_order_time
        self._best_effort = best_effort
        self._law_implied_audits = bool(law_implied_audits)
        self._implied_error_estimates = bool(implied_error_estimates)

        # ------------------------------------------------------------------
        # Wrap Laws.* — one per unique law name.
        # We do NOT use functools.partial or closures here.  Instead we wrap
        # the raw JAX function.  In compute_residuals_torch we pass ALL parameters —
        # tensor fields from state AND scalar constants converted to 0-d torch tensors.
        # ------------------------------------------------------------------
        self._wrapped_laws: Dict[str, Callable] = {}
        self._law_all_params: Dict[str, List[str]] = {}
        self._law_state_maps: Dict[str, Dict[str, str]] = {}
        for spec in self._laws_spec:
            name = str(spec["name"])
            if name in self._wrapped_laws:
                continue
            fn = _get_fn(spec, Laws)
            all_params = _positional_param_names(fn)
            self._wrapped_laws[name] = wrap_law_torch(fn)
            self._law_all_params[name] = all_params
            self._law_state_maps[name] = dict(spec.get("state_map") or {})

        # ------------------------------------------------------------------
        # Group inference — topological order, wrap each group function.
        # Same strategy as for laws: wrap the raw function, pass ALL params
        # (including scalars from constants as 0-d tensors) in the pipeline.
        # ------------------------------------------------------------------
        law_names_list = [
            str(s["name"])
            for s in self._laws_spec
            if s.get("fn") is None and hasattr(Laws, str(s["name"]))
        ]
        group_specs = implied_group_specs_for_laws(law_names_list)
        self._group_compute_plan: List[Dict[str, Any]] = []
        for gspec in group_specs:
            gname = str(gspec["name"])
            output_key = str(gspec.get("output_key", gname))
            state_map: Dict[str, str] = dict(gspec.get("state_map") or {})
            fn = get_group_fn(gname)
            all_params = group_parameter_names(gname)
            self._group_compute_plan.append({
                "output_key": output_key,
                "wrapped_fn": wrap_law_torch(fn),
                "all_params": all_params,
                "state_map": state_map,
            })

        # ------------------------------------------------------------------
        # Constitutive audit specs — law-implied + user-supplied
        # ------------------------------------------------------------------
        implied_specs = merge_law_implied_audit_specs_torch(
            self._laws_spec, enabled=law_implied_audits
        )
        self._audit_specs: List[Dict[str, Any]] = implied_specs + self._user_constitutive_audit

        # Wrap Models.* for each unique model name referenced by audits.
        # Same strategy: wrap raw function, pass all args as tensors.
        self._wrapped_models: Dict[str, Callable] = {}
        self._model_all_params: Dict[str, List[str]] = {}
        for aspec in self._audit_specs:
            mname = str(aspec["name"])
            if mname in self._wrapped_models:
                continue
            reg = MODEL_FNS.get(mname)
            if reg is None:
                continue
            fn = reg[0]
            all_params = _positional_param_names(fn)
            self._wrapped_models[mname] = wrap_law_torch(fn)
            self._model_all_params[mname] = all_params

        self._wrapped_custom: Dict[str, Callable] = {}
        for cspec in self._constitutive_custom:
            cname = str(cspec["name"])
            cfn = cspec.get("fn")
            if cfn is None:
                raise ValueError(f"constitutive_custom {cname!r} is missing fn")
            self._wrapped_custom[cname] = wrap_law_torch(cfn)

        self._wrapped_bounds: Dict[str, Dict[str, Callable]] = {}
        for bc in self._bound_checks:
            wrapped: Dict[str, Callable] = {}
            if bc.value_fn is not None:
                wrapped["value"] = wrap_law_torch(bc.value_fn)
            if callable(bc.lower):
                wrapped["lower"] = wrap_law_torch(bc.lower)
            if callable(bc.upper):
                wrapped["upper"] = wrap_law_torch(bc.upper)
            self._wrapped_bounds[bc.name] = wrapped

    def _evaluate_bound_torch(
        self, check: BoundCheck, merged: Dict[str, Any]
    ) -> tuple:
        """One-sided violation ``(relu(lower - v) + relu(v - upper)) / scale``."""
        wrapped = self._wrapped_bounds[check.name]
        if "value" in wrapped:
            v = wrapped["value"](merged, self._constants)
        else:
            key = str(check.value_key)
            if key in merged:
                v = merged[key]
            elif key in self._constants:
                v = self._constants[key]
            else:
                raise KeyError(
                    f"bound check {check.name!r}: value key {key!r} not found in state or constants"
                )
        if not isinstance(v, torch.Tensor):
            v = _to_tensor(v)

        def _as_bound(slot: str, raw_bound: Any) -> Optional[torch.Tensor]:
            if raw_bound is None:
                return None
            if slot in wrapped:
                b = wrapped[slot](merged, self._constants)
            else:
                b = raw_bound
            if not isinstance(b, torch.Tensor):
                b = torch.as_tensor(float(b), dtype=v.dtype, device=v.device)
            return b.to(device=v.device, dtype=v.dtype)

        lo = _as_bound("lower", check.lower)
        hi = _as_bound("upper", check.upper)
        viol = torch.zeros_like(v)
        clamped = v
        if lo is not None:
            viol = viol + torch.relu(lo - v)
            clamped = torch.maximum(clamped, lo)
        if hi is not None:
            viol = viol + torch.relu(v - hi)
            clamped = torch.minimum(clamped, hi)
        viol = viol / float(check.scale)
        debug = {
            "pred": v,
            "implied": clamped,
            "raw": v - clamped,
            "delta": viol,
            "mode": "bound",
            "output_key": check.value_key or check.name,
            "law_name": None,
            "category": "constitutive",
            "model_name": f"bound:{check.name}",
            "state_map": {},
        }
        return viol, debug

    # ------------------------------------------------------------------
    # Primary compute method
    # ------------------------------------------------------------------

    def compute_residuals_torch(
        self,
        state: Dict[str, Any],
        *,
        state_ref: Optional[Dict[str, Any]] = None,
        apply_nondim: bool = False,
        run_mode: str = "training",
    ) -> Dict[str, Any]:
        """
        Compute physics residuals from a (possibly dimensional) state dict.

        Execution order mirrors JAX :meth:`ResidualEngine.compute_residuals`:

        1. Optional :func:`dimensional_to_nd_torch`
        2. ``user_fns`` materialisation
        3. :func:`apply_derived_state_chain_torch`
        4. Group inference (wrapped ``Groups.*``)
        5. Optional Path-B FD fill
        6. Law residuals (wrapped ``Laws.*``)
        7. Constitutive implied-delta audits
        8. ``data/`` key differences when *state_ref* provided (eval mode)

        Parameters
        ----------
        state:
            Input state dict (torch.Tensor values or Python scalars).
        state_ref:
            Optional reference state for ``ref_delta`` audits (eval mode).
        apply_nondim:
            Apply :func:`dimensional_to_nd_torch` before processing.
            Requires ``scales`` to be set on the engine.
        run_mode:
            ``"training"`` (default) or ``"eval"``.  ``"eval"`` enables
            ``ref_delta`` and ``data/`` computation.

        Returns
        -------
        Dict[str, Any]
            ``{"laws": {...}, "constitutive": {...}, "data": {...}}``
        """
        if run_mode not in ("training", "eval"):
            raise ValueError("run_mode must be 'training' or 'eval'")
        if self._derivatives == "supplied_only" and self._path_b_fill:
            raise ValueError(
                "derivatives='supplied_only' cannot be combined with path_b_fill; "
                "supply every derivative or use derivatives='auto'"
            )

        # Outputs follow the incoming tensor device. JAX placement is decided
        # inside wrap_law_torch.
        orig_device = _device_of(state)
        state = dict(state)

        # 1. user_fns materialisation (physical state)
        state = self._materialise_user_fns(state)

        # 2. Derived state chain
        if self._derived_state_chain:
            state, chain_warns = apply_derived_state_chain_torch(
                state, self._constants, self._derived_state_chain
            )
            for w in chain_warns:
                warnings.warn(f"TorchResidualEngine derived_state: {w}", UserWarning, stacklevel=2)

        # 3. Group inference on physical state (before ND conversion)
        merged = {**self._constants, **state}
        for plan in self._group_compute_plan:
            out_key = plan["output_key"]
            if out_key in merged:
                continue  # already provided
            all_params = plan["all_params"]
            state_map = plan["state_map"]
            # Build resolved param keys (state_map[p] or p directly)
            resolved_keys = [state_map.get(p, p) for p in all_params]
            if self._best_effort and any(k not in merged for k in resolved_keys):
                continue
            args = [_to_tensor(merged[k]) for k in resolved_keys]
            try:
                result = plan["wrapped_fn"](*args)
                merged[out_key] = result
                state[out_key] = result
            except Exception as exc:  # noqa: BLE001
                if not self._best_effort:
                    raise
                warnings.warn(
                    f"TorchResidualEngine group {out_key}: {exc}", UserWarning, stacklevel=2
                )

        # 4. Optional nondim (after groups on physical state)
        if apply_nondim:
            from moju.monitor.nondim_inference import infer_nondim_scales

            law_names = [str(s["name"]) for s in self._laws_spec]
            if self._scales is not None:
                nd_scales = self._scales
            else:
                nd_scales, _ = infer_nondim_scales(
                    law_names,
                    state,
                    self._constants,
                    self._nondim_scales_overrides,
                    law_specs=self._laws_spec,
                )
            state = dimensional_to_nd_torch(state, nd_scales, warn_unknown=False)
            merged = {**self._constants, **state}

        # 5. Path-B derivative fill (FD or spectral spatial)
        if self._path_b_fill:
            state, pb_warns = fill_path_b_derivatives_torch(
                state,
                laws_spec=self._laws_spec,
                constants=self._constants,
                diff_method=self._path_b_diff_method,  # type: ignore[arg-type]
                periodic=self._path_b_periodic,
                fd_order=self._path_b_fd_order,
                fd_order_time=self._path_b_fd_order_time,
            )
            for w in pb_warns:
                warnings.warn(f"TorchResidualEngine path_b: {w}", UserWarning, stacklevel=2)
            merged = {**self._constants, **state}

        # 6. Law residuals — pass ALL params as tensors (scalars become 0-d)
        law_residuals: Dict[str, Any] = {}
        for spec in self._laws_spec:
            name = str(spec["name"])
            all_params = self._law_all_params[name]
            state_map = self._law_state_maps.get(name) or {}
            # Merge spec-level constants (highest priority)
            spec_consts = spec.get("constants") or {}
            effective_merged = {**merged, **spec_consts}
            resolved_keys = [state_map.get(k, k) for k in all_params]
            if self._best_effort and any(k not in effective_merged for k in resolved_keys):
                continue
            args = []
            try:
                for k in resolved_keys:
                    args.append(_to_tensor(effective_merged[k]))
                result = self._wrapped_laws[name](*args)
                law_residuals[name] = _restore_device({"r": result}, orig_device)["r"]
            except Exception as exc:  # noqa: BLE001
                if not self._best_effort:
                    raise
                warnings.warn(
                    f"TorchResidualEngine law {name}: {exc}", UserWarning, stacklevel=2
                )

        # 7. Constitutive audits — pass ALL model params as tensors
        constitutive_residuals: Dict[str, Any] = {}
        closure_debug: Dict[str, Dict[str, Any]] = {}
        for aspec in self._audit_specs:
            mname = str(aspec["name"])
            if mname not in self._wrapped_models:
                continue
            basename = str(aspec.get("residual_basename") or mname)
            state_map: Dict[str, str] = dict(aspec.get("state_map") or {})
            fn_wrapped = self._wrapped_models[mname]
            # Use all model function params (not just those in state_map)
            # so the wrapped fn with its real signature receives all args
            all_model_params = self._model_all_params[mname]

            # Implied delta (with debug sidecar for visualisation)
            result, debug = compute_implied_delta_torch_with_debug(
                fn_wrapped=fn_wrapped,
                arg_names=all_model_params,
                state_map=state_map,
                state_pred=merged,
                constants=self._constants,
                implied_fn_torch=aspec.get("implied_fn_torch"),
                output_key=aspec.get("output_key"),
            )
            if result is not None:
                r = _restore_device({"r": result}, orig_device)["r"]
                constitutive_residuals[f"{basename}/implied_delta"] = r
            if debug is not None:
                law_name = None
                if "/law_" in basename:
                    try:
                        law_name = basename.split("/law_", 1)[1]
                    except Exception:  # noqa: BLE001
                        law_name = None
                debug["law_name"] = law_name
                debug["category"] = "constitutive"
                debug["model_name"] = mname
                debug["state_map"] = dict(state_map)
                closure_debug[basename] = debug

            # Ref delta (eval mode only)
            if run_mode == "eval" and state_ref is not None and aspec.get("include_ref_delta", True):
                ref_merged = {**self._constants, **state_ref}
                ref_result = compute_ref_delta_torch(
                    fn_wrapped=fn_wrapped,
                    arg_names=all_model_params,
                    output_key=str(aspec.get("output_key") or mname),
                    state_map=state_map,
                    state_pred=merged,
                    state_ref=ref_merged,
                    constants=self._constants,
                    ref_delta_ref_key=aspec.get("ref_delta_ref_key"),
                )
                if ref_result is not None:
                    r = _restore_device({"r": ref_result}, orig_device)["r"]
                    constitutive_residuals[f"{basename}/ref_delta"] = r

        for cspec in self._constitutive_custom:
            cname = str(cspec["name"])
            try:
                arr = self._wrapped_custom[cname](merged, self._constants)
            except Exception as exc:  # noqa: BLE001
                if not self._best_effort:
                    raise
                warnings.warn(
                    f"TorchResidualEngine constitutive_custom {cname}: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            if arr is None:
                continue
            if not isinstance(arr, torch.Tensor):
                arr = _to_tensor(arr)
            constitutive_residuals[f"custom/{cname}"] = _restore_device({"r": arr}, orig_device)["r"]

        for bc in self._bound_checks:
            try:
                viol, bdebug = self._evaluate_bound_torch(bc, merged)
            except KeyError as err:
                if not self._best_effort:
                    raise
                warnings.warn(
                    f"TorchResidualEngine bound {bc.name}: {err}", UserWarning, stacklevel=2
                )
                continue
            bkey = f"bound/{bc.name}/violation"
            constitutive_residuals[bkey] = _restore_device({"r": viol}, orig_device)["r"]
            closure_debug[bkey] = bdebug

        # 8. Data comparison (eval mode)
        data_residuals: Dict[str, Any] = {}
        if run_mode == "eval" and state_ref is not None:
            common = set(state.keys()) & set(state_ref.keys())
            for k in common:
                try:
                    diff = _to_tensor(state_ref[k]) - _to_tensor(state[k])
                    data_residuals[k] = _restore_device({"r": diff}, orig_device)["r"]
                except Exception:  # noqa: BLE001
                    pass

        out: Dict[str, Any] = {}
        if law_residuals:
            out["laws"] = law_residuals
        if constitutive_residuals:
            out["constitutive"] = constitutive_residuals
        if data_residuals:
            out["data"] = data_residuals
        if closure_debug:
            out["closure_debug"] = closure_debug
        return out

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def build_loss(
        self,
        residual_dict: Dict[str, Any],
        *,
        law_weights: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """
        Weighted R_eff loss over ``laws/`` keys.

        Matches :func:`moju.monitor.auditor.build_loss` exactly.
        """
        return build_loss_torch(residual_dict, law_weights=law_weights)

    def training_loss(
        self,
        state: Dict[str, Any],
        *,
        apply_nondim: bool = False,
        law_weights: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """
        Single-call training loss: nondim → residuals → R_eff loss.

        Returns a scalar ``torch.Tensor`` with full autograd support.

        Parameters
        ----------
        state:
            Physical or nondimensional state dict.
        apply_nondim:
            Apply ``dimensional_to_nd_torch`` before law evaluation.
        law_weights:
            Optional per-law weights passed to :func:`build_loss_torch`.
        """
        residuals = self.compute_residuals_torch(state, apply_nondim=apply_nondim)
        return self.build_loss(residuals, law_weights=law_weights)

    def audit(
        self,
        state: Dict[str, Any],
        *,
        state_ref: Optional[Dict[str, Any]] = None,
        apply_nondim: bool = False,
        r_ref: Optional[Dict[str, float]] = None,
        export_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full Moju audit via the JAX ``ResidualEngine`` (eval mode).

        Detaches all tensors, converts to numpy, runs the JAX engine, and
        calls :func:`moju.monitor.audit`.  Not differentiable; intended for
        post-training analysis.

        Returns
        -------
        Dict[str, Any]
            Full report: ``overall_admissibility_score``,
            ``overall_admissibility_level``, ``per_key``, ``per_category``,
            ``log``, ``last_residual_dict``.
        """
        import numpy as np
        from moju.monitor import ResidualEngine
        from moju.monitor.auditor import audit as jax_audit

        def _to_numpy(d: Dict[str, Any]) -> Dict[str, Any]:
            out = {}
            for k, v in d.items():
                if isinstance(v, torch.Tensor):
                    out[k] = v.detach().cpu().numpy()
                else:
                    out[k] = v
            return out

        state_np = _to_numpy(state)
        state_ref_np = _to_numpy(state_ref) if state_ref is not None else None

        eff_state_units = "dimensional" if apply_nondim else self._state_units

        jax_engine = ResidualEngine(
            laws=self._laws_spec,
            constants=self._constants,
            constitutive_audit=self._user_constitutive_audit,
            constitutive_custom=self._constitutive_custom,
            bound_checks=self._bound_checks,
            derivatives=self._derivatives,
            derived_state_chain=self._derived_state_chain if self._derived_state_chain else None,
            law_implied_audits=self._law_implied_audits,
            law_scale_mode=self._law_scale_mode,
            state_units=eff_state_units,
            nondim_scales=self._scales,
            nondim_scales_overrides=self._nondim_scales_overrides or None,
            implied_metric=self._implied_metric,
            implied_percentile=self._implied_percentile,
            implied_noise_normalization=self._implied_noise_normalization,
            regions=self._regions,
            region_names=self._region_names,
            region_min_points=self._region_min_points,
        )
        from moju.monitor.path_b_derivatives import PathBGridConfig

        residual_dict = jax_engine.compute_residuals(
            state_pred=state_np,
            state_ref=state_ref_np,
            run_mode="eval",
            state_units=eff_state_units,
            law_scale_mode=self._law_scale_mode,
            auto_path_b_derivatives=(
                PathBGridConfig(
                    fd_order=self._path_b_fd_order,
                    fd_order_time=self._path_b_fd_order_time,
                    diff_method=self._path_b_diff_method,  # type: ignore[arg-type]
                    periodic=self._path_b_periodic,
                )
                if self._path_b_fill
                else False
            ),
            fill_law_fd=bool(self._path_b_fill),
            weighted_norms=True,
        )
        log = jax_engine.log
        report = jax_audit(
            log,
            r_ref=r_ref,
            export_dir=export_dir,
            last_residual_dict=residual_dict,
        )
        report["log"] = log
        report["last_residual_dict"] = residual_dict
        return report

    def visualize(self, log: List[Dict[str, Any]], **kwargs: Any) -> Any:
        """
        Plotly visualisation of Moju audit log.

        Delegates to :func:`moju.monitor.visualize`.  Call :meth:`audit`
        first to obtain a ``log`` list, then pass ``report["log"]`` here.
        """
        from moju.monitor.auditor import visualize as jax_visualize
        return jax_visualize(log, **kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _materialise_user_fns(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Call user_fns for any key not yet in state."""
        if not self._user_fns:
            return state
        state = dict(state)
        merged = {**self._constants, **state}
        for key, fn in self._user_fns.items():
            if key in state:
                continue
            sig_params = list(inspect.signature(fn).parameters.keys())
            if any(p not in merged for p in sig_params):
                continue
            args = [merged[p] for p in sig_params]
            try:
                state[key] = fn(*args)
                merged[key] = state[key]
            except Exception as exc:  # noqa: BLE001
                if not self._best_effort:
                    raise
                warnings.warn(
                    f"TorchResidualEngine user_fn {key!r}: {exc}",
                    UserWarning,
                    stacklevel=3,
                )
        return state
