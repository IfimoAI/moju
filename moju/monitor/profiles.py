"""
Results-architecture profiles (Moju 2.10.0 / schema 2.2).

Profile ids are frozen for this release; docs may stamp them as ``*-2026.1``.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Tuple

PROFILE_STAMP = "2026.1"

PROFILE_ALIASES = {
    "core": "core",
    f"core-{PROFILE_STAMP}": "core",
    "consistency": "consistency",
    f"consistency-{PROFILE_STAMP}": "consistency",
    "credibility": "credibility",
    f"credibility-{PROFILE_STAMP}": "credibility",
    "fsi": "fsi",
    f"fsi-{PROFILE_STAMP}": "fsi",
    "full": "full",
    f"full-{PROFILE_STAMP}": "full",
}

# Check family ids referenced by profiles (Layer 2 / 3 / 4).
CONSISTENCY_CHECKS: FrozenSet[str] = frozenset(
    {
        "boundary",
        "initial_condition",
        "conservation",
        "force_field",
        "oscillator",
        "frame",
        "interface_energy",
    }
)
FSI_CHECKS: FrozenSet[str] = frozenset(
    {"oscillator", "force_field", "frame", "interface_energy"}
)
CREDIBILITY_CHECKS: FrozenSet[str] = frozenset(
    {"statistical_convergence", "grid_convergence"}
)
REFERENCE_CHECKS: FrozenSet[str] = frozenset({"reference_comparison"})

PROFILE_CHECK_SETS: Dict[str, FrozenSet[str]] = {
    "core": frozenset(),
    "consistency": CONSISTENCY_CHECKS,
    "credibility": CREDIBILITY_CHECKS,
    "fsi": FSI_CHECKS,
    "full": CONSISTENCY_CHECKS | CREDIBILITY_CHECKS | REFERENCE_CHECKS,
}


def resolve_profile(profile: Optional[str]) -> Tuple[str, str]:
    """
    Return ``(canonical_id, stamped_id)``.

    ``None`` / ``\"\"`` / ``\"core\"`` → core.
    """
    if profile is None or str(profile).strip() == "":
        canon = "core"
    else:
        key = str(profile).strip().lower()
        if key not in PROFILE_ALIASES:
            raise ValueError(
                f"Unknown results profile {profile!r}; expected one of "
                f"{sorted(set(PROFILE_ALIASES.values()))} (optional -{PROFILE_STAMP} stamp)"
            )
        canon = PROFILE_ALIASES[key]
    return canon, f"{canon}-{PROFILE_STAMP}"


def profile_required_checks(canonical: str) -> FrozenSet[str]:
    return PROFILE_CHECK_SETS[canonical]
