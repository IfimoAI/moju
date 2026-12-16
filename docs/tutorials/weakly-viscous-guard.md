# Weakly-viscous implied-identifiability guard

This guard applies when recovering **governing parameters** (such as viscosity)
**inferred pointwise from the field and compared with their declared values** —
coefficients of the governing equations, not turbulence or eddy viscosity
(`implied_*` APIs unchanged).

Opt-in constant `implied_min_term_ratio` (recommended \(r_{\min}=0.05\)) rejects
points where the constitutive basis is too weak relative to the dominant
balance before trusting \(\beta\). Default remains **off** (legacy
bit-identical).

Gate: [`docs/design/2.9.1-item2-results.md`](../design/2.9.1-item2-results.md)
(amendment **2-R**; seeds **11301–11420**; WV \(\beta\in\{1,2,5,10\}\)).

## Usage

```python
from moju.monitor import ResidualEngine

eng = ResidualEngine(
    laws=[{"name": "momentum_navier_stokes", "state_map": {...}}],
    law_implied_audits=True,
    constants={
        "rho": 1.0,
        "U": 1.0,
        "L": 1.0,
        "implied_min_term_ratio": 0.05,
        "implied_min_term_ratio_eps": 1e-3,  # τ_ε for ε_T floor
    },
)
```

Omit `implied_min_term_ratio` (or set `None`) for legacy behaviour. With
`implied_error_estimates=True`, the error-aware form of the guard is used.
