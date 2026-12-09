# Calibrated patch implied-parameter verdicts

Moju 2.7.0 can replace the legacy term-fraction identifiability gate with an
**opt-in** calibrated patch pipeline: patches → noise-aware half-width `Y` →
conformal scale `s` → patch verdicts. Defaults stay on `"legacy"` (2.6.0).

## Enable

```python
engine = ResidualEngine(
    laws=[...],
    constants={..., "alpha": alpha_decl, "implied_conformal_scale": s},
    implied_error_estimates=True,
    implied_identifiability="calibrated_patch",
    implied_patch={"size_1d": 8, "size_2d": 8},
    implied_noise_estimate="spectral_tail",  # or "level_residual"
    implied_conformal=True,
)
```

Core helpers (also usable without the engine) live in
`moju.monitor.implied_calibrated_patch`.

## What changes

- Units of inference are **patches** (1D: 8 points; 2D: 8×8), not single grid points.
- Half-width `Y` combines truncation/residual proxies with a spectral-tail noise term.
- Conformal `s ≥ 1` is learned on a calibration seed split; evaluation uses `ν̃ ± s Y`.
- Like-for-like metrics broadcast each retained patch value to its member points.

## Limitations

- Smoothing and resolution-consistency audits are deferred to 2.8.
- Conformal calibration assumes exchangeability within a fixture family.
- Held-out trained-surrogate wave cells are report-only (criterion 1I).
- Burgers case-study / 2.6.0 §1b fixtures are forbidden for tuning this feature.
