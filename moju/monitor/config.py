from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class AuditSpec:
    """
    Typed config for a Model audit (constitutive closure).

    - name: Models.<name>
    - output_key: state key for F output (used for ref_delta and implied_delta evaluation)
    - state_map: function arg name -> state key
    - implied_value_key (optional): state/constants key holding implied constitutive value;
      residual constitutive/<name>/implied_delta is always a **nondimensional** discrepancy vs
      ``F(pred args)`` (see ``moju.monitor.closure_registry``). Mutually exclusive with
      implied_fn. Omitted if key missing (same as other closures returning None).
    - implied_fn (optional, Python only): (merged_state, constants) -> array or None; not
      serialized in to_dict(). Use audit_spec_to_engine_dict() when building ResidualEngine.
    """

    name: str
    output_key: str
    state_map: Dict[str, str]
    implied_value_key: Optional[str] = None
    implied_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Any]] = field(
        default=None, repr=False, compare=False
    )
    # Optional residual subdirectory for flat log keys (law-linked implied audits).
    residual_basename: Optional[str] = None
    # When False, skip F(pred)-F(ref) even if state_ref is set.
    include_ref_delta: bool = True
    # Optional reference tensor key for ref_delta denominator (|ref|); else symmetric scale.
    ref_delta_ref_key: Optional[str] = None
    # Optional user callable (``user_fns[pred_fn_key]``) used instead of ``Models.<name>``.
    pred_fn_key: Optional[str] = None
    pred_state_map: Optional[Dict[str, str]] = None

    def to_dict(self) -> Dict[str, Any]:
        # implied_fn omitted (not JSON-serializable); use audit_spec_to_engine_dict for engine.
        d = {
            "name": self.name,
            "output_key": self.output_key,
            "state_map": dict(self.state_map),
            "implied_value_key": self.implied_value_key,
            "residual_basename": self.residual_basename,
            "include_ref_delta": self.include_ref_delta,
            "ref_delta_ref_key": self.ref_delta_ref_key,
        }
        if self.pred_fn_key is not None:
            d["pred_fn_key"] = self.pred_fn_key
            d["pred_state_map"] = dict(self.pred_state_map or {})
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AuditSpec":
        removed_keys = {
            "predicted_spatial",
            "predicted_temporal",
            "chain_output",
            "closure_mode",
            "quadrature_weights",
            "chain_spatial_axes",
            "invariance_pi_constant",
            "invariance_compare_keys",
            "invariance_scale_c",
        }
        legacy = sorted(k for k in removed_keys if k in (d or {}))
        if legacy:
            raise ValueError(
                "AuditSpec no longer supports removed keys "
                f"{legacy}. Scaling audit and π-constant fields were removed from Moju; "
                "use constitutive_audit only."
            )
        legacy2 = sorted(
            k
            for k in ("scaling_custom", "implied_delta_ref_key")
            if k in (d or {})
        )
        if legacy2:
            raise ValueError(
                f"AuditSpec: remove unsupported keys {legacy2}. "
                "implied_delta is now the model-normalised fractional residual; "
                "implied_delta_ref_key has no effect and must be removed."
            )
        return AuditSpec(
            name=d["name"],
            output_key=d["output_key"],
            state_map=dict(d.get("state_map") or {}),
            implied_value_key=(d.get("implied_value_key") or None),
            implied_fn=d.get("implied_fn"),
            residual_basename=(d.get("residual_basename") or None),
            include_ref_delta=bool(d.get("include_ref_delta", True)),
            ref_delta_ref_key=(d.get("ref_delta_ref_key") or None),
            pred_fn_key=(d.get("pred_fn_key") or None),
            pred_state_map=(dict(d["pred_state_map"]) if d.get("pred_state_map") else None),
        )


def audit_spec_to_engine_dict(spec: AuditSpec) -> Dict[str, Any]:
    """Like AuditSpec.to_dict() but attaches implied_fn for in-memory ResidualEngine specs."""
    d = spec.to_dict()
    if spec.implied_fn is not None:
        d["implied_fn"] = spec.implied_fn
    return d


@dataclass(frozen=True)
class MonitorConfig:
    constants: Dict[str, Any] = field(default_factory=dict)
    laws: List[Dict[str, Any]] = field(default_factory=list)
    groups: List[Dict[str, Any]] = field(default_factory=list)
    # When True (default), prepend auto implied_delta rows from :mod:`moju.monitor.law_implied_diagnostics`
    # for each selected law (e.g. Fourier -> thermal_diffusivity balance T_t − α_model·T_laplacian).
    law_implied_audits: bool = True
    # Moju 2.6.0: opt-in per-point implied-parameter error half-widths (default off).
    implied_error_estimates: bool = False
    constitutive_audit: List[AuditSpec] = field(default_factory=list)
    constitutive_custom: List[Dict[str, Any]] = field(default_factory=list)
    # Ordered steps: each {"output_key": str, "expr": dict} evaluated before groups / FD / laws.
    derived_state_chain: List[Dict[str, Any]] = field(default_factory=list)

    # Default field names for Studio / NPZ hints.
    primary_fields: List[str] = field(
        default_factory=lambda: ["T", "u", "v", "w", "p", "rho"]
    )

    # Optional Path A state builder (callable is not JSON-serializable; excluded from to_dict)
    state_builder: Optional[Callable[..., Dict[str, Any]]] = None

    # Governing-law R_norm scale: "auto" (term-balance, default) or "fixed" (1e-2 gauge).
    law_scale_mode: str = "auto"
    # Path B state convention: "nondimensional" (default) or "dimensional" (SI → auto ND).
    state_units: str = "nondimensional"
    # Partial overrides for :class:`~moju.piratio.nondim.NondimScales` (JSON-serializable).
    nondim_scales: Optional[Dict[str, Any]] = None
    # Dimensional mode: {state_key: KeyDeclaration | {"base", "time_order", "space_order"}}.
    state_declarations: Dict[str, Any] = field(default_factory=dict)
    # Dimensional mode policy for keys with no scaling rule or declaration: "warn" | "error".
    undeclared_keys: str = "warn"
    # "auto" (Moju may fill derivatives) or "supplied_only" (every derivative must be supplied).
    derivatives: str = "auto"
    # Inequality checks (BoundCheck or dict); callables are not serialized by to_dict().
    bound_checks: List[Any] = field(default_factory=list)
    # Callables for user_fns (not serialized).
    user_fns: Dict[str, Callable[..., Any]] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "constants": dict(self.constants),
            "laws": list(self.laws),
            "groups": list(self.groups),
            "law_implied_audits": bool(self.law_implied_audits),
            "implied_error_estimates": bool(self.implied_error_estimates),
            "constitutive_audit": [s.to_dict() for s in self.constitutive_audit],
            "constitutive_custom": list(self.constitutive_custom),
            "derived_state_chain": list(self.derived_state_chain),
            "primary_fields": list(self.primary_fields),
            "law_scale_mode": str(self.law_scale_mode),
            "state_units": str(self.state_units),
        }
        if self.nondim_scales:
            d["nondim_scales"] = dict(self.nondim_scales)
        if self.state_declarations:
            from moju.monitor.types import KeyDeclaration

            d["state_declarations"] = {
                k: KeyDeclaration.coerce(v).to_dict() for k, v in self.state_declarations.items()
            }
        if self.undeclared_keys != "warn":
            d["undeclared_keys"] = self.undeclared_keys
        if self.derivatives != "auto":
            d["derivatives"] = self.derivatives
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "MonitorConfig":
        """Parse and validate; raises if removed scaling_audit / pi_constant keys are present."""
        legacy_sc = d.get("scaling_custom") or []
        if legacy_sc:
            raise ValueError(
                "MonitorConfig no longer supports scaling_custom; remove it from JSON."
            )
        if "scaling_audit" in d:
            raise ValueError(
                "MonitorConfig no longer supports scaling_audit (Groups.* closure audits and "
                "π-constant were removed). Remove scaling_audit from your config; run similarity "
                "sweeps outside ResidualEngine if needed."
            )
        pi_keys = [
            k
            for k in (
                "pi_constant_law_defaults_enabled",
                "pi_constant_default_c",
                "pi_constant_law_group_overrides",
                "pi_constant_extra_groups",
                "pi_constant_default_compare_keys",
            )
            if k in d
        ]
        if pi_keys:
            raise ValueError(
                "MonitorConfig no longer supports π-constant law defaults "
                f"({pi_keys}). Remove these keys from your config."
            )
        from moju.monitor.nondim_scales_parse import validate_law_scale_mode, validate_state_units

        return MonitorConfig(
            constants=dict(d.get("constants") or {}),
            laws=list(d.get("laws") or []),
            groups=list(d.get("groups") or []),
            law_implied_audits=bool(d.get("law_implied_audits", True)),
            implied_error_estimates=bool(d.get("implied_error_estimates", False)),
            constitutive_audit=[AuditSpec.from_dict(x) for x in (d.get("constitutive_audit") or [])],
            constitutive_custom=list(d.get("constitutive_custom") or []),
            derived_state_chain=list(d.get("derived_state_chain") or []),
            primary_fields=list(d.get("primary_fields") or ["T", "u", "v", "w", "p", "rho"]),
            law_scale_mode=validate_law_scale_mode(d.get("law_scale_mode", "auto")),
            state_units=validate_state_units(d.get("state_units", "nondimensional")),
            nondim_scales=(dict(d["nondim_scales"]) if d.get("nondim_scales") else None),
            state_declarations=dict(d.get("state_declarations") or {}),
            undeclared_keys=str(d.get("undeclared_keys", "warn")),
            derivatives=str(d.get("derivatives", "auto")),
        )
