# Integral conservation budgets

Moju can score **global** and rectangular **control-volume** conservation balances as an
**opt-in** residual category. With no specs, overall admissibility matches the default
(2.7.0) product. Supports **1D and 2D** rectangular volumes.

**Release status (2.8.0):** registered criteria **3A / 3B / 3D fail under strict signed-leak
scoring** on 2D noisy twins → **DROP** from the release go/no-go. See
[`docs/design/2.8.0-item3-results.md`](../design/2.8.0-item3-results.md). The API below
documents the evaluated design; it is not a shipped 2.8.0 feature.

## Specs

```python
from moju.monitor import ConservationSpec, ResidualEngine, audit

engine = ResidualEngine(
    laws=[...],
    constants={"hx": hx, "ht": ht},  # add hy for 2D
    conservation_specs=[
        ConservationSpec(quantity="mass", volume="global"),
        ConservationSpec(
            quantity="mass",
            volume={"name": "left_half", "bounds": (0, n // 2)},
        ),
        # 2D rectangular box (fields shaped (nt, ny, nx)):
        ConservationSpec(
            quantity="mass",
            volume={"name": "sw", "bounds_x": (0, nx // 2), "bounds_y": (0, ny // 2)},
        ),
    ],
)
residuals = engine.compute_residuals(state, run_mode="eval")
report = audit(engine.log, last_residual_dict=residuals)
```

State conventions:

| Quantity | Density / field | Flux (1D / 2D) | Source |
|----------|-----------------|----------------|--------|
| mass | `rho` (or `mass` / `u`) | `rho_u` / (`rho_u`,`rho_v`) | `mass_source` |
| momentum | `momentum` / `rho_u` | `momentum_flux` / `_x`,`_y` | `momentum_source` |
| energy | `energy` / `e` | `energy_flux` / `_x`,`_y` | `energy_source` |

## Error floor (four-term)

\[
E_{\mathrm{floor}} = E_{\mathrm{quad}} + E_{\mathrm{trunc}} + E_{\mathrm{round}} + E_{\mathrm{noise}}
\]

- **Quadrature** — trapezoid relative scale (\(\varepsilon_q=10^{-6}\)).
- **Truncation** — higher finite differences of \(I(t)\) and face fluxes (order 2).
- **Roundoff** — dtype machine-ε × stencil \(L_1/h\).
- **Noise (correlation-aware)** — spectral-tail (level-residual fallback) on the
  **realized** control-volume integral \(I(t)\) and face-flux time series, so spatial
  correlation is folded into \(\mathrm{Var}(I)\) before the time-difference stencil
  \(\sum c_k^2/h_t^2\).

Flag when \(\mathrm{imbalance} \ge \kappa\,E_{\mathrm{floor}}\) with **κ = 3**.

## Report fields

- `per_key["conservation/<quantity>/<volume_id>"]` — residual is
  `|imbalance| / error_floor` (scored with `scale_k = 1`)
- `conservation_budgets`: quantity, volume_id, ndim, imbalance, error_floor, ratio,
  failure_type, kappa, **floor_quad / floor_trunc / floor_round / floor_noise**,
  noise_method, truncation_status
- `failure_types`: `conservation_mass` / `conservation_momentum` / `conservation_energy`

## Registered evaluation figures

![Detection vs amplitude](figures/conservation_detection_vs_amplitude.png)

![False-alarm by twin](figures/conservation_false_alarm_by_twin.png)

![Floor breakdown](figures/conservation_floor_breakdown.png)

![Floor tightness](figures/conservation_floor_tightness.png)

![Absolute sensitivity](figures/conservation_absolute_sensitivity.png)

## Limitations

- Specs are caller-declared; Moju does not infer conserved densities from the PDE.
- **Absolute sensitivity (3I), noisy twins:** with noise at \(10^{-3}\times\|\rho\|_{\mathrm{rms}}\)
  (and the registered white/pink suite including \(10^{-4}\)), mass losses of about
  **1% of ∫ρ** are detected reliably, about **0.1%** only sometimes, and about
  **0.01%** not at all. Quoted from the registered 3I table (detection rates):

  | dim | 0.01% of ∫ρ | 0.1% | 1% |
  |-----|------------:|-----:|---:|
  | 1D noisy | 0.00 | 0.27 | 0.80 |
  | 2D noisy | 0.00 | 0.53 | 1.00 |

- **Strict signed leaks:** on 2D noisy twins, pooled per-sign detection at 3× floor is
  **0.933** (below the 0.95 gate); sparse 3D rate **0.800**. Either-sign aggregation is
  not used for go/no-go.
- **Self-masking:** fluctuating (sinusoidal-in-time) leaks at mid/high frequency relative
  to the time grid can inflate \(E_{\mathrm{noise}}\) (rise up to ~13× vs the leak-free
  noisy twin at high frequency) and drop detection to ~0 even at 10× floor. Steady leaks
  are the acceptance design point; rapidly oscillating sinks are a known blind spot of a
  noise floor estimated from \(I(t)\).
- 2D fixtures use rectangular index boxes; non-rectangular masks are supported via an
  explicit `mask` in the volume mapping but are outside the registered acceptance grid.
