# Moju tutorials

Tutorials that mention **implied** / constitutive audits mean the pointwise
inference of a **governing parameter** (scalar) or **closure term** (vector /
tensor) versus the declared value or model. For laminar laws that quantity is
the governing coefficient, not an eddy viscosity; for turbulence-closure rows
the audit compares the closure’s viscous term with what the field implies.
API names (`implied_*`, …) are unchanged.

## 2.10.0
- [Schema 2.2 results report card](results-report-card.md)
- [Interface energy balance](interface-energy.md)
- [Batched evaluate side specs](batched-evaluate-side-specs.md)
- [Weakly-viscous implied guard](weakly-viscous-guard.md)

## 2.8.0
- [Integral conservation budgets](conservation-budgets.md)
- [Boundary- and initial-condition audit](boundary-ic-audit.md)
- [Strakeline cylinder pack](strakeline-cylinder-pack.md)
- [Strakeline S1 — moving-frame momentum](strakeline-moving-frame.md)
- [Strakeline S3 — oscillator implied C_m, C_v](strakeline-oscillator.md)
- [Calibrated patch implied verdicts](calibrated-patch-verdicts.md)

## 2.7.0
- [Agent interface (JSON / CLI / MCP)](agent-interface.md)

## 2.6.0
- [Per-point error estimates `Y`](implied-error-estimates.md)
- [Implied verdicts + coarse-grid warning](implied-verdicts-and-coarse-grid.md)
- [Tuning the legacy identifiability gate](tuning-implied-identifiability-gate.md)
- [Adapters and dataset loaders](adapters-and-datasets.md)
- [Training callback](moju-audit-callback.md)
- [HTML report / model card](audit-html-report.md)
- [Deferred items](deferred-2.7.0.md)
