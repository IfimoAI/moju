# Integral conservation budgets

Moju 2.7.0 can score **global** and control-volume conservation balances as an
**opt-in** residual category. With no specs, overall admissibility matches 2.6.0.

**Release status:** registered criterion **3C** failed on noisy clean twins when
∫ρ was **not** restored after noise (amendment 4). See
[`docs/design/2.7.0-item3-results.md`](../design/2.7.0-item3-results.md). The
API remains opt-in; the release gate for item 3 is **DROP**.

## Specs

```python
from moju.monitor import ConservationSpec, ResidualEngine, audit

engine = ResidualEngine(
    laws=[...],
    constants={"hx": hx, "ht": ht},
    conservation_specs=[
        ConservationSpec(quantity="mass", volume="global"),
        ConservationSpec(quantity="momentum", volume={"name": "left_half", "bounds": (0, n // 2)}),
        ConservationSpec(quantity="energy", volume="global"),
    ],
)
residuals = engine.compute_residuals(state, run_mode="eval")
report = audit(engine.log, last_residual_dict=residuals)
```

State conventions (1D):

| Quantity | Density / field | Flux | Source |
|----------|-----------------|------|--------|
| mass | `rho` (or `mass` / `u`) | `rho_u` / `mass_flux` | `mass_source` |
| momentum | `momentum` / `rho_u` | `momentum_flux` | `momentum_source` |
| energy | `energy` / `e` | `energy_flux` | `energy_source` |

## Report fields

- `per_key["conservation/<quantity>/<volume_id>"]` — residual is
  `|imbalance| / error_floor` (scored with `scale_k = 1`)
- `conservation_budgets`: `{quantity, volume_id, imbalance, error_floor, ratio, failure_type, kappa}`
- `failure_types`: `conservation_mass` / `conservation_momentum` / `conservation_energy`

Design flag threshold: **κ = 3** (`|imbalance| ≥ κ × error_floor`). The error floor
comes from quadrature / spacing scales on the density and flux (not the source
magnitude), matching the clean-twin amplitude grid in the 2.7.0 plan.

## Registered evaluation figures

False-alarm rate on clean twins (3C ≤ 0.01 required on **each** twin class).
Noisy twins use σ ∈ {1e-4, 1e-3}×‖ρ‖_rms without restoring the integral:

![Conservation false-alarm by twin](figures/conservation_false_alarm_by_twin.png)

## Limitations

- Specs are caller-declared; Moju does not infer conserved densities from the PDE.
- 2.7.0 budgets are 1D control volumes (global or index bounds / masks).
- Acceptance used analytic, FD, and noisy clean twins with seeds `601…615`.
