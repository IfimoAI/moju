# Per-point implied-parameter error estimates (`Y`)

Constitutive audits infer a **governing parameter** or **closure term** pointwise
and compare it with the declared value or model. For laminar laws (including the
Burgers examples on this page) the inferred quantity is the governing coefficient,
not an eddy viscosity; for turbulence-closure rows the audit compares the
closure’s viscous term with what the field implies. API names (`implied_*`,
`ImpliedPropertyResult`, …) are unchanged.

Moju 2.6.0 ships opt-in half-widths `Y` for registry implied makers (PR A).
**Default audits leave estimates off** so published 2.5.0 scores reproduce.

## Enable

```python
from moju.monitor import ResidualEngine

eng = ResidualEngine(
    laws=[{"name": "burgers_equation"}],
    constants={"nu": 0.01},
    implied_error_estimates=True,  # default False
)
```

When enabled, `ImpliedPropertyResult.meta` gains:

- `error_half_width` — array like the implied value
- `truncation_reliable` — boolean mask from the three-level FD probe
- `error_provenance` — probe / dtype / formula notes

Standalone helper: `estimate_implied_error(state, constants, law_name=...)` in
`moju.monitor.implied_error_estimates` (include coordinate arrays `x` / `t` in `state`
for Path-B Richardson probes).

## How to read `Y`

Treat `ν̃ ± Y` as a **diagnostic interval**, not a gate. On realistic surrogate
fields only a small fraction of points have `truncation_reliable=True` under the
shipped PR A rule (~0.3% on the held-out Burgers `64×64` case-study grid; ~5% on
finer stored subsamples). Always mask on reliability before interpreting coverage.

The error-based **identifiability gate** was **not** shipped in 2.6.0 (`DROP_PR_B`);
see `docs/design/2.6.0-pr-a2-results.md` and issue #59 for the 2.7.0 redesign.
