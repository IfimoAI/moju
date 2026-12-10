# Integral conservation budgets

Moju can score **global** and rectangular **control-volume** conservation balances as an
**opt-in** residual category. With no specs, overall admissibility matches the default
(2.7.0) product. Supports **1D and 2D** rectangular volumes.

**Release status (2.8.0):** **v3 SHIP** — dual mean∨RMS with Šidák noise-only
threshold (κ_s = 3.321). See
[`docs/design/2.8.0-item3-v3-results.md`](../design/2.8.0-item3-v3-results.md).
History: v1 DROP ([`2.8.0-item3-results.md`](../design/2.8.0-item3-results.md));
v2 confirmation DROP ([`2.8.0-item3-v2-results.md`](../design/2.8.0-item3-v2-results.md)).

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

## Dual checks (mean ∨ RMS)

Budget residual \(B(t) = \partial_t I + \mathrm{surface} - \int S\). Two scalars, two floors,
one combined flag (κ = 3):

\[
T_{\mathrm{rms}} = \mathrm{RMS}_t|B|,
\quad
E_{\mathrm{floor,rms}}
  = E_{\mathrm{quad}} + E_{\mathrm{trunc}} + E_{\mathrm{round}} + E_{\mathrm{noise,rms}}
\]

\[
T_{\mathrm{mean}} = \bigl|\mathrm{mean}_t B\bigr|,
\quad
E_{\mathrm{noise,mean}} = E_{\mathrm{noise,rms}} / \sqrt{n_{\mathrm{eff}}},
\quad
E_{\mathrm{floor,mean}}
  = E_{\mathrm{quad}} + E_{\mathrm{trunc}} + E_{\mathrm{round}} + E_{\mathrm{noise,mean}}
\]

Flag when \(T_{\mathrm{mean}} \ge \kappa E_{\mathrm{floor,mean}}\) **or**
\(T_{\mathrm{rms}} \ge \kappa E_{\mathrm{floor,rms}}\). The scored residual is
\(\max(\mathrm{ratio_{mean}},\mathrm{ratio_{rms}})\) with `scale_k = 1`.

\(n_{\mathrm{eff}}\) comes from the ACF of \(B(t)\) (exponential lag-1 fallback), clipped
to \([1,n_t]\). Systematic floors (quad / trunc / round) do **not** average down.

### Error-floor terms

- **Quadrature** — trapezoid relative scale (\(\varepsilon_q=10^{-6}\)).
- **Truncation** — higher finite differences of \(I(t)\) and face fluxes (order 2).
- **Roundoff** — dtype machine-ε × stencil \(L_1/h\).
- **Noise (correlation-aware)** — spectral-tail (level-residual fallback) on the
  **realized** control-volume integral \(I(t)\) and face-flux time series, so spatial
  correlation is folded into \(\mathrm{Var}(I)\) before the time-difference stencil
  \(\sum c_k^2/h_t^2\).

## Report fields

- `per_key["conservation/<quantity>/<volume_id>"]` — residual is
  `max(ratio_mean, ratio_rms)` (scored with `scale_k = 1`)
- `conservation_budgets`: quantity, volume_id, ndim,
  `imbalance` (\(T_{\mathrm{rms}}\)), `imbalance_mean`,
  `error_floor` / `error_floor_mean`, `ratio` / `ratio_rms` / `ratio_mean`,
  `n_eff`, `flagged`, failure_type, kappa,
  **floor_quad / floor_trunc / floor_round / floor_noise / floor_noise_mean**,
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
- **Absolute sensitivity (3I), noisy twins:** with the registered white/pink suite,
  mass losses of about **1% of ∫ρ** are detected reliably; about **0.1%** often;
  about **0.01%** only sometimes. Quoted from the v2 3I table:

  | dim | 0.01% of ∫ρ | 0.1% | 1% |
  |-----|------------:|-----:|---:|
  | 1D noisy | 0.13 | 0.53 | 1.00 |
  | 2D noisy | 0.27 | 0.87 | 1.00 |

- **Self-masking:** fluctuating (sinusoidal-in-time) leaks at mid/high frequency relative
  to the time grid can inflate \(E_{\mathrm{noise}}\) and drop RMS detection; the mean
  check helps sustained leaks but not zero-mean oscillating sinks. Steady leaks are the
  acceptance design point.
- 2D fixtures use rectangular index boxes; non-rectangular masks are supported via an
  explicit `mask` in the volume mapping but are outside the registered acceptance grid.
