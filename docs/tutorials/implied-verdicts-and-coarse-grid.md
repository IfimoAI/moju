# Implied verdicts and the coarse-grid warning

Implied parameters here are **governing parameters** (such as viscosity) **inferred pointwise from the field and compared with their declared values** — coefficients of the governing equations, not turbulence or eddy viscosity (`implied_*` APIs unchanged). The Cole–Hopf Burgers example below is **laminar**.

Requires `implied_error_estimates=True` (PR C). Defaults unchanged when estimates are off.

## Verdicts

`compute_verdicts(value, error_half_width, truncation_reliable, identifiable, nu_decl)`
labels each point relative to a declared parameter among identifiable ∩ reliable points:

- `consistent_within_error` — declared lies in `[ν̃−Y, ν̃+Y]`
- `departs_beyond_error` — declared lies outside that interval
- `unreliable` / `not_identifiable` when masks require it

Example on analytic Cole–Hopf Burgers (`ν=0.01`, grid `96×48`):

![Verdict fractions](figures/implied_verdicts_cole_hopf.png)

## Coarse-grid warning

`MojuCoarseGridWarning` / `coarse_grid_warning_stats` (defaults **ρ = 0.5**,
**f = 0.25**) flag grids where too large a fraction of points look unreliable for
truncation probes. Wired into the audit report when estimates are enabled.

Use the warning as a grid-quality signal, not as a substitute for refining the
mesh or switching to Path A / autodiff derivatives.
