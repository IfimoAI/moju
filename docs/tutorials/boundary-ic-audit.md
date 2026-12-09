# Boundary- and initial-condition audit

Moju 2.7.0 can score declared boundary and initial conditions as **opt-in**
residual categories. With no specs, overall admissibility matches 2.6.0.

## Specs

```python
from moju.monitor import (
    BoundarySpec,
    InitialConditionSpec,
    ResidualEngine,
    audit,
)

boundary_specs = [
    BoundarySpec(kind="dirichlet", segment="left", value=0.0, state_key="u"),
    BoundarySpec(kind="dirichlet", segment="right", value=0.0, state_key="u"),
    BoundarySpec(kind="neumann", segment="left", value=0.0, state_key="u"),
    BoundarySpec(kind="periodic", segment="left", value=0.0, state_key="u"),
    BoundarySpec(kind="noslip", segment="left", value=0.0, state_key="u"),
]
ic_specs = [
    InitialConditionSpec(state_key="u", value=u0, t0=0.0),
]

engine = ResidualEngine(
    laws=[...],
    constants={...},
    boundary_specs=boundary_specs,
    initial_condition_specs=ic_specs,
)
residuals = engine.compute_residuals(state, run_mode="eval")
report = audit(engine.log, last_residual_dict=residuals)
```

Supported kinds: Dirichlet, Neumann, periodic, no-slip, and initial-condition match.

## Report fields

When specs are provided:

- `per_key["boundary_conditions/<segment>/<kind>"]`
- `per_key["initial_conditions/<state_key>"]`
- `per_category["boundary_conditions"]` / `["initial_conditions"]`
- `violation_locations`: `{failure_type, segment|time, index_or_bbox, r_norm, score}`
- `failure_types`: taxonomy labels present on the opt-in set

`failure_type` values: `bc_dirichlet`, `bc_neumann`, `bc_periodic`, `bc_noslip`, `ic_match`.

In `run_mode="eval"`, opted-in BC/IC categories enter the overall score (minimum of
present categories). Training mode still rolls up laws and constitutive only.

## Neumann gradients

Prefer a supplied `u_x` / `u_grad` in state (Path B or analytic). Otherwise Moju
falls back to a finite-difference estimate using `constants["hx"]` or `state["x"]`.

## Limitations

- Specs are caller-declared; Moju does not infer BCs from the PDE form.
- Residuals are scored on the declared segment / initial slice only.
- False-alarm and detection criteria were fixed on analytic, FD, and noisy clean
  twins before evaluation (see `docs/design/2.7.0-plan.md` §2).
