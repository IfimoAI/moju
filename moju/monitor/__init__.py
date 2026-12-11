"""Monitor: ResidualEngine, build_loss, audit, visualize for residuals and training monitoring."""

from moju.monitor.audit_meta import audit_meta, build_audit_meta, format_audit_meta_plain_summary
from moju.monitor.auditor import (
    ResidualEngine,
    admissibility_level,
    audit,
    evaluate,
    build_loss,
    build_minimal_residual_engine,
    build_monitor_visualize_bundle,
    configure_r_eff,
    list_constitutive_models,
    list_scaling_closure_ids,
    visualize,
)
from moju.monitor.law_group_inference import (
    build_law_spec_identity,
    implied_group_specs_for_laws,
    merge_implied_groups_first,
)
from moju.monitor.monitor_log_export import (
    export_monitor_log,
    get_monitor_log_export,
    monitor_log_export_to_bundle,
    monitor_log_export_to_jsonable,
)
from moju.monitor.spatial_rnorm_panels import build_spatial_rnorm_panels_from_residuals
from moju.monitor.config import AuditSpec, MonitorConfig, audit_spec_to_engine_dict
from moju.monitor.derivative_provenance import MissingSuppliedDerivativeError
from moju.monitor.derived_state_chain import (
    apply_derived_state_chain,
    eval_derived_expr,
    all_ref_keys_from_chain,
    keys_produced_by_chain,
)
from moju.monitor.law_fd_recipes import (
    fill_law_fd_from_primitives,
    list_law_fd_supported_laws,
)
from moju.monitor.implied_scoring import (
    DEFAULT_IMPLIED_METRIC,
    DEFAULT_IMPLIED_PERCENTILE,
    parse_implied_scoring_options,
    resolve_implied_scoring_options,
    score_from_r_max,
)
from moju.monitor.evaluation_coverage import (
    DEFAULT_NONFINITE_POLICY,
    TIER_INCOMPLETE,
    coverage_from_residual,
    validate_nonfinite_policy,
)
from moju.monitor.regions import (
    DEFAULT_REGION_MIN_POINTS,
    normalize_regions,
    percentile_tail_adequacy,
    validate_region_min_points,
)
from moju.monitor.law_implied_diagnostics import (
    DEFAULT_IMPLIED_TERM_FRACTION,
    ImpliedPropertyResult,
    LawImpliedCheck,
    implied_by_projection,
    effective_audit_specs_for_fragment,
    law_implied_unsupported_reasons,
    list_laws_with_implied_diagnostics,
    merge_fragment_law_implied_audit_specs,
    merge_law_implied_audit_specs,
)
from moju.monitor.implied_error_estimates import (
    ImpliedErrorEstimate,
    estimate_implied_error,
)
from moju.monitor.implied_verdicts import (
    MojuCoarseGridWarning,
    coarse_grid_warning_stats,
    compute_verdicts,
)
from moju.monitor.model_derived_registry import (
    MODEL_DERIVED_REGISTRY,
    ModelDerivedBridge,
    collect_group_input_state_keys,
    enrich_derived_state_from_constitutive_audits,
)
from moju.monitor.path_b_derivatives import (
    PathBGridConfig,
    fill_path_b_derivatives,
    fill_path_b_spectral,
)
from moju.monitor.fd_stencils import (
    diff1_uniform,
    diff2_uniform,
    effective_fd_order,
    mixed_diff_uniform,
    validate_fd_order,
)
from moju.monitor.weighted_norms import (
    structured_point_weights,
    trapezoid_weights_1d,
    weighted_rms,
    weights_from_state,
)
from moju.monitor.curvilinear import (
    fill_vector_grad_lap_polar,
    gradient_curvilinear_2d,
    gradient_polar_physical,
    laplacian_curvilinear_2d,
    mapping_metrics_2d,
)
from moju.monitor.resolution_sensor import build_resolution_sensor_report
from moju.monitor.derivative_metadata import DerivativeKeyMeta, check_derivative_consistency
from moju.monitor.derivative_error import DEFAULT_DERIVATIVE_ERROR_RATIO
from moju.monitor.eval_mask import boundary_distance_mask
from moju.monitor.visualize_labels import pretty_category_name, pretty_residual_key
from moju.monitor.tiers import (
    TIER_CUTOFFS,
    TIER_DEFINITION,
    TIER_NON_SCORED,
    TIER_ORDER,
    tier_definition,
    tier_for_score,
    tier_rank,
)
from moju.monitor.report_html import write_audit_html, write_model_card_snippet
from moju.monitor.report_card import write_report_card
from moju.monitor.profiles import PROFILE_CHECK_SETS, PROFILE_STAMP, resolve_profile
from moju.monitor.types import (
    REPORT_SCHEMA_VERSION,
    AuditReport,
    BoundCheck,
    ConstitutiveCustomSpec,
    GroupSpec,
    KeyDeclaration,
    LawSpec,
    Scoring,
    report_json_schema,
)
from moju.monitor.conservation import ConservationSpec
from moju.monitor.boundary_ic import BoundarySpec, InitialConditionSpec
from moju.monitor.frame_acceleration import FrameAccelerationSpec
from moju.monitor.oscillator import OscillatorSpec, stokes_wang_coefficients
from moju.monitor.reference_registry import ReferenceRelationRegistry, check_reference
from moju.monitor.force_field import BodySurface, ForceFieldSpec, evaluate_force_field
from moju.monitor.interface_energy import (
    InterfaceEnergySpec,
    TAU_E,
    SCALE_REGISTERED,
    SCALE_STRUCTURAL,
    evaluate_interface_energy,
)

__all__ = [
    "audit_meta",
    "build_audit_meta",
    "format_audit_meta_plain_summary",
    "ResidualEngine",
    "admissibility_level",
    "configure_r_eff",
    "build_loss",
    "build_minimal_residual_engine",
    "audit",
    "evaluate",
    "build_monitor_visualize_bundle",
    "export_monitor_log",
    "get_monitor_log_export",
    "monitor_log_export_to_bundle",
    "monitor_log_export_to_jsonable",
    "visualize",
    "list_constitutive_models",
    "list_scaling_closure_ids",
    "AuditSpec",
    "MonitorConfig",
    "audit_spec_to_engine_dict",
    "apply_derived_state_chain",
    "eval_derived_expr",
    "all_ref_keys_from_chain",
    "keys_produced_by_chain",
    "PathBGridConfig",
    "fill_path_b_derivatives",
    "fill_path_b_spectral",
    "fill_law_fd_from_primitives",
    "list_law_fd_supported_laws",
    "DEFAULT_IMPLIED_TERM_FRACTION",
    "DEFAULT_IMPLIED_METRIC",
    "DEFAULT_IMPLIED_PERCENTILE",
    "parse_implied_scoring_options",
    "resolve_implied_scoring_options",
    "score_from_r_max",
    "DEFAULT_NONFINITE_POLICY",
    "TIER_INCOMPLETE",
    "coverage_from_residual",
    "validate_nonfinite_policy",
    "DEFAULT_REGION_MIN_POINTS",
    "normalize_regions",
    "percentile_tail_adequacy",
    "validate_region_min_points",
    "ImpliedPropertyResult",
    "ImpliedErrorEstimate",
    "estimate_implied_error",
    "MojuCoarseGridWarning",
    "coarse_grid_warning_stats",
    "compute_verdicts",
    "effective_audit_specs_for_fragment",
    "law_implied_unsupported_reasons",
    "list_laws_with_implied_diagnostics",
    "merge_law_implied_audit_specs",
    "merge_fragment_law_implied_audit_specs",
    "MODEL_DERIVED_REGISTRY",
    "ModelDerivedBridge",
    "collect_group_input_state_keys",
    "enrich_derived_state_from_constitutive_audits",
    "pretty_residual_key",
    "pretty_category_name",
    "build_spatial_rnorm_panels_from_residuals",
    "build_law_spec_identity",
    "implied_group_specs_for_laws",
    "merge_implied_groups_first",
    "TIER_CUTOFFS",
    "TIER_DEFINITION",
    "TIER_NON_SCORED",
    "TIER_ORDER",
    "tier_definition",
    "tier_for_score",
    "tier_rank",
    "REPORT_SCHEMA_VERSION",
    "write_audit_html",
    "write_model_card_snippet",
    "write_report_card",
    "PROFILE_CHECK_SETS",
    "PROFILE_STAMP",
    "resolve_profile",
    "AuditReport",
    "BoundCheck",
    "BoundarySpec",
    "ConservationSpec",
    "FrameAccelerationSpec",
    "OscillatorSpec",
    "stokes_wang_coefficients",
    "BodySurface",
    "ForceFieldSpec",
    "evaluate_force_field",
    "InterfaceEnergySpec",
    "TAU_E",
    "SCALE_REGISTERED",
    "SCALE_STRUCTURAL",
    "evaluate_interface_energy",
    "ReferenceRelationRegistry",
    "check_reference",
    "ConstitutiveCustomSpec",
    "InitialConditionSpec",
    "GroupSpec",
    "KeyDeclaration",
    "LawSpec",
    "Scoring",
    "report_json_schema",
    "LawImpliedCheck",
    "implied_by_projection",
    "MissingSuppliedDerivativeError",
    "diff1_uniform",
    "diff2_uniform",
    "mixed_diff_uniform",
    "validate_fd_order",
    "effective_fd_order",
    "structured_point_weights",
    "trapezoid_weights_1d",
    "weighted_rms",
    "weights_from_state",
    "gradient_curvilinear_2d",
    "gradient_polar_physical",
    "laplacian_curvilinear_2d",
    "fill_vector_grad_lap_polar",
    "mapping_metrics_2d",
    "build_resolution_sensor_report",
    "DerivativeKeyMeta",
    "check_derivative_consistency",
    "DEFAULT_DERIVATIVE_ERROR_RATIO",
    "boundary_distance_mask",
]
