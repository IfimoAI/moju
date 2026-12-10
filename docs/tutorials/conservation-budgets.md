# Integral conservation budgets

Moju can score **global** and rectangular **control-volume** conservation balances as an
**opt-in** residual category. With no specs, overall admissibility matches the default
(2.7.0) product. Supports **1D and 2D** rectangular volumes.

**Release status (2.8.0):** registered criteria **3A–3F** and **3H** passed on analytic,
FD, and noisy clean twins (1D and 2D). See
[`docs/design/2.8.0-item3-results.md`](../design/2.8.0-item3-results.md).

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

Detection vs leak amplitude (× floor), FAR by twin class (with 95% UCB), floor breakdown,
floor tightness (3H), and absolute sensitivity (3I):

![Detection vs amplitude](figures/conservation_detection_vs_amplitude.png)

![False-alarm by twin](figures/conservation_false_alarm_by_twin.png)

![Floor breakdown](figures/conservation_floor_breakdown.png)

![Floor tightness](figures/conservation_floor_tightness.png)

![Absolute sensitivity](figures/conservation_absolute_sensitivity.png)

## Limitations

- Specs are caller-declared; Moju does not infer conserved densities from the PDE.
- Absolute leaks (3I): on **noisy** twins, mass losses of **0.01% of ∫ρ** are typically
  below the noise-aware floor (detection ≈ 0 in the registered suite). At **0.1%** detection
  is partial; at **1%** it is high. Prefer relative-to-floor amplitudes when comparing
  against the κ = 3 rule under surrogate-like noise.
- 2D fixtures use rectangular index boxes; non-rectangular masks are supported via an
  explicit `mask` in the volume mapping but are outside the registered acceptance grid.
