# Tuning the implied-parameter identifiability gate

Implied parameters are **governing parameters** (such as viscosity or Reynolds number)
**inferred pointwise from the field and compared with their declared values** —
coefficients of the governing equations, not a turbulence or eddy viscosity
(`implied_*` APIs unchanged). Burgers examples on this page are **laminar**.

This page documents the **legacy** (default) identifiability controls in Moju 2.6.0.
The error-based gate proposed for 2.6.0 was **not shipped** (DROP_PR_B); see
`docs/design/2.6.0-pr-a2-results.md` and issue #59 for the 2.7.0 redesign.

## What each knob controls

| Parameter | Default | Role |
|-----------|---------|------|
| `implied_term_fraction` | `0.1` | Viscous (or analogous) term must be at least this fraction of the largest competing term, otherwise the point is not identifiable. |
| `implied_fit_quality_fraction` | same family as term fraction | Residual fit-quality threshold for the pointwise LSQ / quotient construction. |
| `implied_min_identifiable_fraction` | (engine default) | If too few points pass, the whole field may be marked not identifiable. |
| `implied_min_identifiable_count` | (engine default) | Absolute count floor companion to the fraction. |

Pass them via `MonitorConfig` / `ResidualEngine` constants (or the Studio form fields that map to those constants).

## How to change them

```python
from moju.monitor import ResidualEngine

eng = ResidualEngine(
    laws=[{"name": "burgers_equation"}],
    constants={
        "nu": 0.01,
        "implied_term_fraction": 0.05,          # looser than default 0.1
        "implied_fit_quality_fraction": 0.05,
        "implied_min_identifiable_fraction": 0.0,
        "implied_min_identifiable_count": 1,
    },
)
```

## What changes when you loosen or tighten

Fixture: analytic Cole–Hopf Burgers on a `128×64` grid (`ν=0.01`), already in-repo via
`moju.monitor.analytic_flows.cole_hopf_burgers_1d`.

Measured identifiable fraction vs `implied_term_fraction` (with fit quality matched):

| term fraction | identifiable fraction |
|--------------:|----------------------:|
| 0.05 | 0.786 |
| 0.10 | 0.715 |
| 0.20 | 0.625 |
| 0.40 | 0.511 |

![Term-fraction sweep](figures/identifiability_term_fraction_sweep.png)

**Loosening** (smaller term fraction) retains more points, including locations where the
viscous term is a small share of the residual budget — those points are poorly conditioned
for recovering `ν`, so the implied value can be noisy or biased even when the audit still
emits a number.

**Tightening** (larger term fraction) drops marginal points and usually raises the quality
of the retained set at the cost of coverage.

## Warning

Loosening the threshold retains points where the maker denominator is weak relative to
other terms. Treat those implied values as provisional; do not interpret a larger
identifiable fraction as stronger physics evidence by itself.
