#!/usr/bin/env python3
"""Report-only descriptives for REPORT.md (does not alter recorded comparison JSON)."""

from __future__ import annotations

import json

import numpy as np

from common import BURGERS_MOJU_GRIDS, BURGERS_VISCOSITY, RESULTS, write_json_allowing_null
from run_burgers_implied import (
    build_field,
    certified_nu,
    grid_nodes,
    moju_implied,
    sample_enclosures,
)


def interval_distance_to_value(lo, hi, value):
    """Signed gap: 0 if value ∈ [lo, hi], else signed distance outside."""
    out = np.zeros_like(lo, dtype=float)
    below = hi < value
    above = lo > value
    out[below] = value - hi[below]
    out[above] = lo[above] - value
    return out


def summarize(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    qs = np.quantile(a, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]).tolist()
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "quantiles": {
            "0": qs[0],
            "0.25": qs[1],
            "0.5": qs[2],
            "0.75": qs[3],
            "0.9": qs[4],
            "0.95": qs[5],
            "1": qs[6],
        },
    }


def main() -> None:
    recorded = json.loads((RESULTS / "burgers_implied.json").read_text())
    field = build_field()
    grids = []
    for nx, nt in BURGERS_MOJU_GRIDS:
        print(f"descriptives {nx}x{nt}", flush=True)
        x, t = grid_nodes(nx, nt)
        enc = sample_enclosures(field, x, t)
        nu_lo, nu_hi, unbounded = certified_nu(enc)
        primary = moju_implied(x, t, enc["u_mid"], boundary_closure="matching")
        ident = primary["identifiable_mask"]
        over_cautious = (~ident) & (~unbounded) & np.isfinite(nu_lo) & np.isfinite(nu_hi)
        finite = ~unbounded & np.isfinite(nu_lo) & np.isfinite(nu_hi)
        ident_finite = ident & finite

        includes_nu = ident_finite & (nu_lo <= BURGERS_VISCOSITY) & (nu_hi >= BURGERS_VISCOSITY)
        excludes_nu = ident_finite & ((nu_hi < BURGERS_VISCOSITY) | (nu_lo > BURGERS_VISCOSITY))

        dist = interval_distance_to_value(nu_lo, nu_hi, BURGERS_VISCOSITY)
        rel_dist = dist / BURGERS_VISCOSITY
        width = nu_hi - nu_lo
        rel_width = width / BURGERS_VISCOSITY

        # Match recorded containment fields (sanity check; do not rewrite them).
        rec = next(g for g in recorded["grids"] if g["nx"] == nx and g["nt"] == nt)

        grids.append(
            {
                "nx": nx,
                "nt": nt,
                "n_identifiable": int(ident.sum()),
                "n_identifiable_finite_cert": int(ident_finite.sum()),
                "n_includes_declared_nu": int(includes_nu.sum()),
                "n_excludes_declared_nu": int(excludes_nu.sum()),
                "fraction_includes_declared_nu": None
                if int(ident_finite.sum()) == 0
                else float(includes_nu.sum() / ident_finite.sum()),
                "rel_distance_declared_nu_identifiable": summarize(rel_dist[ident_finite]),
                "rel_distance_declared_nu_excluding": summarize(rel_dist[excludes_nu]),
                "rel_width_identifiable": summarize(rel_width[ident_finite]),
                "rel_width_over_cautious": summarize(rel_width[over_cautious]),
                "recorded_fraction_contained": rec["fraction_contained"],
                "recorded_worst_excess": rec["worst_excess"],
                "recorded_allowance": rec["allowance"],
                "recorded_allowance_uncontrolled": rec["allowance_uncontrolled"],
                "recorded_n_over_cautious": rec["n_over_cautious"],
                "recorded_n_false_identifiable": rec["n_false_identifiable"],
            }
        )

    payload = {
        "stage": "report_descriptives",
        "declared_viscosity": BURGERS_VISCOSITY,
        "note": (
            "Descriptive only for REPORT.md. Does not change PLAN rules, allowances, "
            "or results/burgers_implied.json."
        ),
        "grids": grids,
    }
    write_json_allowing_null(RESULTS / "report_descriptives.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
