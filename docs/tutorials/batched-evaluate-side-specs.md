# Batched `evaluate` and side specs

In 2.10.0, `evaluate(...)` on the batched path attaches Boundary / IC /
Conservation / Frame / ForceField / Oscillator / InterfaceEnergy the same way
the loop path does. Specs are applied or raise; they are never dropped
silently.

Gate: [`docs/design/2.9.1-item1-results.md`](../design/2.9.1-item1-results.md)
(amendment **1-R**; seeds **11201–11260**; stacked \(\tau\) for FF2).

## Usage

```python
from moju.monitor import (
    BoundarySpec,
    ResidualEngine,
    evaluate,
)

eng = ResidualEngine(
    laws=[...],
    constants={...},
    boundary_specs=[
        BoundarySpec(kind="dirichlet", segment="left", value=0.0, state_key="u"),
    ],
)
reports = evaluate(eng, [state_a, state_b])
assert reports[0]["execution"] == "batched"
# side scores appear under per_key / conservation_budgets / force_field_reports
```

Nested non-array state (for example ForceField `tau` as a dict) still falls
back to the loop path, where specs already ran. For a batched ForceField path,
pass stacked \(\tau\) with last axis \((\tau_{xx},\tau_{yy},\tau_{xy})\).
