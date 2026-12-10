# Boundary- and initial-condition audit

Moju can score declared boundary and initial conditions as **opt-in** residual
categories. With no specs, overall admissibility matches the default product.

**Release status (2.8.0):** **SHIP** under noise-aware floors for all kinds (worst-point
+ EV correction). See [`docs/design/2.8.0-item2-results.md`](../design/2.8.0-item2-results.md)
(2.7.0 DROP: [`2.7.0-item2-results.md`](../design/2.7.0-item2-results.md)).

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

Named faces (`left`/`right`/…) select domain edges. Explicit masks are supported via
`segment={"name": "...", "mask": bool_array}` for non-face geometry (see Strakeline plan
for curved cylinder no-slip).

## Noise-aware floors

Each segment is scored by its **worst-point** |r| against

\[
E_{\mathrm{floor}}
  = \max\bigl(\varepsilon_{\mathrm{ref}},\, E_{\mathrm{noise}}/R_\star\bigr),
\qquad \varepsilon_{\mathrm{ref}}=10^{-2},\quad R_\star=0.1,
\]

with \(E_{\mathrm{noise}}=\hat\sigma\,c(N)\) and
\(c(N)=\max(\sqrt{2\ln N},\sqrt{2\ln(2N/\alpha)})\) (α=0.05). Periodic uses \(\hat\sigma\)
on the face-difference series. Report fields include `floor_noise`, `error_floor`,
`ev_correction`, `n_samples`, `noise_method`.

## Registered evaluation figures

![Detection vs amplitude](figures/bc_ic_detection_vs_amplitude.png)

![False-alarm by twin](figures/bc_ic_false_alarm_by_twin.png)

## Limitations

- Specs are caller-declared; Moju does not infer BCs from the PDE.
- Noise-aware floors use face/IC strips; very short strips rely on a sample-std
  envelope around the conservation noise estimator.
- Curved / masked walls (e.g. cylinder no-slip on a regular grid) need an explicit
  mask and carry near-wall interpolation error — see the Strakeline pack plan.
- **Limitation:** masked curved-wall no-slip checks were **not** validated on noisy
  data in the 2.8.0 BC/IC gates (domain faces only). In 2.9.0 evaluation the noisy
  false-alarm rate on a cylinder mask was **0.033–0.040**.
