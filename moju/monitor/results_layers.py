"""
Schema 2.2 layer / check attachment for audit reports (additive).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from moju.monitor.profiles import profile_required_checks, resolve_profile

LAYER1 = "physics_admissibility"
LAYER2 = "physics_consistency"
LAYER3 = "numerical_credibility"
LAYER4 = "reference_comparisons"


def _check(
    *,
    family: str,
    name: str,
    layer: str,
    status: str,
    verdict: Optional[str] = None,
    magnitude: Any = None,
    location: Any = None,
    reason: Optional[str] = None,
    profile_required: bool = False,
) -> Dict[str, Any]:
    row = {
        "family": family,
        "name": name,
        "layer": layer,
        "status": status,  # ran | skipped | not_assessable
        "profile_required": bool(profile_required),
    }
    if verdict is not None:
        row["verdict"] = verdict
    if magnitude is not None:
        row["magnitude"] = magnitude
    if location is not None:
        row["location"] = location
    if reason is not None:
        row["reason"] = reason
    return row


def _verdict_from_score(score: Any, *, flagged: bool = False) -> str:
    if flagged:
        return "Flag"
    if score is None:
        return "Not assessable"
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "Not assessable"
    if not (s == s):  # NaN
        return "Not assessable"
    # High Admissibility band ≈ score ≥ ~0.99 at default scales; use 0.9 as Pass floor
    return "Pass" if s >= 0.9 else "Flag"


def _collect_checks(
    report: Mapping[str, Any],
    *,
    required: frozenset,
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    # Layer 1 — always "ran" when keys present
    per_key = report.get("per_key") or {}
    for key, row in per_key.items():
        if not isinstance(row, dict):
            continue
        cat = "constitutive" if key.startswith("constitutive/") else (
            "laws" if key.startswith("laws/") else "other"
        )
        if cat == "other":
            continue
        checks.append(
            _check(
                family="admissibility",
                name=key,
                layer=LAYER1,
                status="ran",
                verdict=row.get("admissibility_level") or _verdict_from_score(row.get("admissibility_score")),
                magnitude=row.get("r_norm"),
                profile_required=False,
            )
        )

    # Layer 2 — conservation
    budgets = report.get("conservation_budgets") or []
    if budgets:
        for b in budgets:
            flagged = bool(b.get("flagged"))
            checks.append(
                _check(
                    family="conservation",
                    name=str(b.get("residual_key") or b.get("quantity") or "conservation"),
                    layer=LAYER2,
                    status="ran",
                    verdict="Flag" if flagged else "Pass",
                    magnitude=b.get("ratio_rms", b.get("ratio")),
                    profile_required="conservation" in required,
                )
            )
    elif "conservation" in required:
        checks.append(
            _check(
                family="conservation",
                name="conservation",
                layer=LAYER2,
                status="skipped",
                reason="no conservation_specs / budgets",
                profile_required=True,
            )
        )

    # Layer 2 — BC/IC via violation_locations
    locs = report.get("violation_locations") or []
    bc_ic = [loc for loc in locs if str(loc.get("category", "")).lower() in ("boundary", "ic", "initial_condition", "bc")]
    if bc_ic:
        for loc in bc_ic:
            fam = "boundary" if "bound" in str(loc.get("category", "")).lower() or str(loc.get("failure_type", "")).startswith("bc") else "initial_condition"
            score = loc.get("score")
            level = loc.get("admissibility_level")
            if level and level not in ("High Admissibility",):
                verd = "Flag"
            else:
                verd = _verdict_from_score(score)
            checks.append(
                _check(
                    family=fam,
                    name=str(loc.get("failure_type") or fam),
                    layer=LAYER2,
                    status="ran",
                    verdict=verd,
                    magnitude=loc.get("r_norm"),
                    location=loc.get("index_or_bbox") or loc.get("segment"),
                    profile_required=fam in required,
                )
            )
    else:
        for fam in ("boundary", "initial_condition"):
            if fam in required:
                checks.append(
                    _check(
                        family=fam,
                        name=fam,
                        layer=LAYER2,
                        status="skipped",
                        reason=f"no {fam} specs / locations",
                        profile_required=True,
                    )
                )

    # Oscillator
    osc = report.get("oscillator_reports") or []
    if osc:
        for row in osc:
            ok = bool(row.get("identifiable"))
            verd = "Pass" if ok and row.get("verdict") == "ok" else (
                "Not assessable" if row.get("verdict") == "not_identifiable" else "Flag"
            )
            checks.append(
                _check(
                    family="oscillator",
                    name=str(row.get("name") or "oscillator"),
                    layer=LAYER2,
                    status="ran",
                    verdict=verd,
                    magnitude=row.get("error_half_width_Cm"),
                    reason=row.get("identifiability_reason"),
                    profile_required="oscillator" in required,
                )
            )
    elif "oscillator" in required:
        checks.append(
            _check(
                family="oscillator",
                name="oscillator",
                layer=LAYER2,
                status="skipped",
                reason="no oscillator_specs",
                profile_required=True,
            )
        )

    # Force field
    ff = report.get("force_field_reports") or []
    if ff:
        for row in ff:
            verd = "Pass" if row.get("verdict") in ("ok", "Pass", True) else (
                "Not assessable" if row.get("verdict") in ("not_identifiable", "Not assessable") else "Flag"
            )
            if isinstance(row.get("pass"), bool):
                verd = "Pass" if row["pass"] else "Flag"
            checks.append(
                _check(
                    family="force_field",
                    name=str(row.get("name") or "force_field"),
                    layer=LAYER2,
                    status="ran",
                    verdict=verd,
                    magnitude=row.get("max_abs_residual") or row.get("r_norm"),
                    profile_required="force_field" in required,
                )
            )
    elif "force_field" in required:
        checks.append(
            _check(
                family="force_field",
                name="force_field",
                layer=LAYER2,
                status="skipped",
                reason="no force_field_specs",
                profile_required=True,
            )
        )

    # Frame / interface energy / credibility / reference — placeholders when required
    for fam, layer, reason in (
        ("frame", LAYER2, "no frame_acceleration"),
        ("interface_energy", LAYER2, "no interface_energy_specs"),
        ("statistical_convergence", LAYER3, "no statistical_convergence_specs"),
        ("grid_convergence", LAYER3, "no grid_convergence / gci inputs"),
        ("reference_comparison", LAYER4, "no reference comparisons"),
    ):
        present = False
        if fam == "frame" and report.get("frame_acceleration_report"):
            present = True
            fr = report["frame_acceleration_report"]
            checks.append(
                _check(
                    family="frame",
                    name="frame",
                    layer=LAYER2,
                    status="ran",
                    verdict="Pass" if fr.get("ok", True) else "Flag",
                    profile_required=fam in required,
                )
            )
        if fam in ("statistical_convergence",) and report.get("statistical_convergence_reports"):
            present = True
            for row in report["statistical_convergence_reports"]:
                checks.append(
                    _check(
                        family=fam,
                        name=str(row.get("name") or fam),
                        layer=LAYER3,
                        status="ran",
                        verdict=str(row.get("verdict") or "Not assessable"),
                        profile_required=fam in required,
                    )
                )
        if fam == "grid_convergence" and report.get("grid_convergence_reports"):
            present = True
            for row in report["grid_convergence_reports"]:
                checks.append(
                    _check(
                        family=fam,
                        name=str(row.get("name") or fam),
                        layer=LAYER3,
                        status="ran",
                        verdict=str(row.get("verdict") or "Pass"),
                        profile_required=fam in required,
                    )
                )
        if fam == "interface_energy" and report.get("interface_energy_reports"):
            present = True
            for row in report["interface_energy_reports"]:
                checks.append(
                    _check(
                        family=fam,
                        name=str(row.get("name") or fam),
                        layer=LAYER2,
                        status="ran",
                        verdict=str(row.get("verdict") or "Pass"),
                        profile_required=fam in required,
                    )
                )
        if fam == "reference_comparison" and report.get("reference_comparisons"):
            present = True
            for row in report["reference_comparisons"]:
                checks.append(
                    _check(
                        family=fam,
                        name=str(row.get("name") or fam),
                        layer=LAYER4,
                        status="ran",
                        verdict=str(row.get("verdict") or "in_band"),
                        profile_required=fam in required,
                    )
                )
        if not present and fam in required:
            checks.append(
                _check(
                    family=fam,
                    name=fam,
                    layer=layer,
                    status="skipped",
                    reason=reason,
                    profile_required=True,
                )
            )

    return checks


def _credibility_summary(checks: Sequence[Mapping[str, Any]], *, canonical: str) -> Optional[str]:
    if canonical == "core":
        return None
    required_ran = [
        c
        for c in checks
        if c.get("profile_required")
        and c.get("layer") in (LAYER2, LAYER3)
        and c.get("status") == "ran"
    ]
    if any(c.get("verdict") == "Flag" for c in required_ran):
        return "issues_found"
    # If nothing required ran, still no_issues when only skipped / NA
    return "no_issues"


def attach_results_architecture(
    report: Dict[str, Any],
    *,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Mutate ``report`` with schema 2.2 layer fields; return it."""
    canonical, stamped = resolve_profile(profile)
    required = profile_required_checks(canonical)
    checks = _collect_checks(report, required=required)
    layers = {
        LAYER1: {
            "in_headline": True,
            "n_checks": sum(1 for c in checks if c["layer"] == LAYER1),
        },
        LAYER2: {
            "in_headline": False,
            "n_checks": sum(1 for c in checks if c["layer"] == LAYER2),
        },
        LAYER3: {
            "in_headline": False,
            "n_checks": sum(1 for c in checks if c["layer"] == LAYER3),
        },
        LAYER4: {
            "in_headline": False,
            "n_checks": sum(1 for c in checks if c["layer"] == LAYER4),
        },
    }
    report["profile"] = canonical
    report["profile_version"] = stamped
    report["layers"] = layers
    report["checks"] = checks
    summary = _credibility_summary(checks, canonical=canonical)
    if summary is not None:
        report["credibility_summary"] = summary
    else:
        report.pop("credibility_summary", None)
    return report
