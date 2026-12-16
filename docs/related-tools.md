# Related tools

This note situates Moju among open tools that check physics consistency of
learned or simulated fields. It is factual and does not claim relative
performance.

## PDECheck

[PDECheck](https://arxiv.org/abs/2606.18200) (arXiv:2606.18200) evaluates learned
simulators with checks aimed at time-stepping consistency, conservation,
perturbation response, and declared scaling laws. It targets the behaviour of
models that advance a state in time under stated PDE structure.

## How Moju differs

Moju is an **admissibility audit** of predicted (or simulated) fields against
user-stated governing laws and constitutive relations. In particular it:

- Infers **governing parameters** (such as viscosity or Reynolds number)
  **pointwise from the field and compares them with their declared values**,
  together with constitutive closures, from the same fields used in the
  residual. These implied parameters (unchanged `implied_*` APIs) are
  coefficients of the governing equations, not a turbulence or eddy viscosity.
  **Identifiability** gating keeps weak or non-informative regions from being
  scored as passes.
- Audits **solver output** as well as surrogates: boundary and initial
  conditions, integral conservation budgets, and (when configured) fluid–structure
  **interface energy** balance, among other opt-in side specs.
- Reports **admissibility scores and tiers** with coverage and provenance, rather
  than a single pass/fail for an entire rollout.

The two projects are complementary: PDECheck emphasises simulator rollouts and
declared scaling behaviour; Moju emphasises residual- and implication-based
audits of fields you already have, including classical CFD or FEM snapshots.
Users may apply either or both depending on the question.
