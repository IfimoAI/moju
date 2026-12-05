#!/usr/bin/env python3
"""Apply the pre-registered reproduction gate to the unchanged residual script output.

Reads results/poisson_1d_residual/summary.json from the locked certification clone.
Exits 0 on a pass and 2 on a fail. Does not rerun certification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SUMMARY = Path(
    "/Users/abiodunolaoye/Documents/Projects/AI/Physics AI/"
    "function-space-certification-no/results/poisson_1d_residual/summary.json"
)

# PLAN.md reproduction gate. format(x, ".3e") must equal these strings.
REQUIRED = {
    "linf_upper": "1.105e-01",
    "linf_width": "1.061e-05",
    "l2_upper": "5.515e-02",
}


def main() -> int:
    summary = json.loads(SUMMARY.read_text())
    lower, upper = summary["residual_linf_interval"]
    checks = {
        "linf_upper": format(float(upper), ".3e"),
        "linf_width": format(float(upper) - float(lower), ".3e"),
        "l2_upper": format(float(summary["residual_l2_upper"]), ".3e"),
    }
    l2_lower = summary.get("residual_l2_lower")
    if l2_lower is not None:
        checks["l2_width"] = format(
            float(summary["residual_l2_upper"]) - float(l2_lower), ".3e"
        )
        required = {**REQUIRED, "l2_width": "1.451e-05"}
    else:
        required = REQUIRED
    mismatches = {key: (checks[key], required[key]) for key in required if checks[key] != required[key]}
    report = {
        "summary_path": str(SUMMARY),
        "checks": checks,
        "required": required,
        "l2_lower_reported": l2_lower is not None,
        "pass": not mismatches,
        "mismatches": mismatches,
        "seconds": summary.get("seconds"),
        "peak_gib": summary.get("peak_gib"),
        "checkpoint_sha256": summary.get("checkpoint_sha256"),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
