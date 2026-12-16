# Calibrated patch implied-parameter verdicts

Constitutive audits infer a governing parameter or closure term pointwise versus
the declared value or model. For laminar laws the inferred quantity is the
governing coefficient, not an eddy viscosity; for turbulence-closure rows the
audit compares the closure’s viscous term with what the field implies. API names
(`implied_identifiability`, `ImpliedPropertyResult`, …) are unchanged.

Moju 2.7.0 can replace the legacy term-fraction identifiability gate with an
**opt-in** calibrated patch pipeline: patches → noise-aware half-width `Y` →
conformal scale `s` → patch verdicts. Defaults stay on `"legacy"` (2.6.0).

**Release status:** **experimental** (2.9.0 record correction — every-cell 1D
re-score of saved `#74` cells fails under amendment E; see
[`docs/design/2.8.0-item1-rescore.md`](../design/2.8.0-item1-rescore.md)).
Still available as opt-in `implied_identifiability="calibrated_patch"`; default
remains `"legacy"`. Originally evaluated in 2.8.0 (#74); see
[`docs/design/2.8.0-item1-results.md`](../design/2.8.0-item1-results.md)
(2.7.0 DROP: [`2.7.0-item1-results.md`](../design/2.7.0-item1-results.md)).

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

## Where `s` comes from (no ground truth)

In real use you do **not** have a true parameter to calibrate against. Coverage
of \(\tilde\nu \pm s Y\) holds only under **exchangeability**: evaluation patches
must resemble the calibration family (same noise process / PDE family).

| Source of `s` | When to use |
|---------------|-------------|
| **User calibration** | Preferred. On a held-in split from *your* data family, call `conformal_scale(...)` (or train offline) and pass `constants["implied_conformal_scale"] = s`. |
| **Engine constant default** | If unset, the engine uses **`s = 1`**. |
| **Shipped family default** | **None.** Evaluation learned `s ≈ 1` on analytic families and `s ≈ 130` on the registered heat MLP — not transferable. |

**Recommendation:** treat calibrated_patch as **experimental**. Ship / run with
**`s = 1`** and an explicit exchangeability warning unless you calibrate on data
exchangeable with the deployment family. Do not rely on a global Moju default
`s` for coverage claims.

When `implied_conformal=False`, or calibration is skipped (`status` /
`skipped_conformal`), the pipeline forces `s = 1`.

## What changes

- Units of inference are **patches** (1D: 8 points; 2D: 8×8), not single grid points.
- Half-width `Y` combines truncation/residual proxies with a spectral-tail noise term.
- Conformal `s ≥ 1` is learned on a calibration seed split; evaluation uses `ν̃ ± s Y`.
- Like-for-like metrics broadcast each retained patch value to its member points.

## Registered evaluation figures

Coverage among retained patches (nominal band shaded) vs patch count:

![Coverage vs n](figures/calibrated_coverage_vs_n.png)

Identifiable fraction: calibrated patch path vs engine `"legacy"` baseline
(same cells; no true-parameter gate):

![Calibrated vs legacy identifiable](figures/calibrated_vs_legacy_identifiable.png)

## Limitations

- Smoothing and resolution-consistency audits are deferred to 2.8.
- Conformal calibration assumes exchangeability within a fixture family.
- Held-out trained-surrogate wave cells are report-only (criterion 1I).
- Burgers case-study / 2.6.0 §1b fixtures are forbidden for tuning this feature.
- Go/no-go DROP: see registration log and item-1 results under `docs/design/`.
