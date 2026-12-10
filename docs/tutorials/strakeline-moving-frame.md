# Strakeline S1 — moving-frame momentum

`FrameAccelerationSpec` audits moving-frame momentum residuals (budget and law).
Defaults leave the frame term **off**. Full evaluation: `docs/design/2.8.0-item-s1-results.md`.

## Limitation — noisy law residual

On noisy twins (σ ∈ {1×10⁻⁴, 1×10⁻³} × field scale, white and pink), **law** residual
detection reaches rate ≥ 0.95 only at these injected amplitudes (multiples of the S1A
residual scale). Listed value is the smallest tested amplitude with detection ≥ 0.95:

| colour / σ | Primary | Confirmation |
|------------|--------:|-------------:|
| white / 1×10⁻⁴ | **5×** (0.00 at 3×) | **5×** (0.00 at 3×) |
| white / 1×10⁻³ | **5×** (0.50 at 3×) | **5×** (0.38 at 3×) |
| pink / 1×10⁻⁴ | **5×** (0.00 at 3×) | **5×** (0.00 at 3×) |
| pink / 1×10⁻³ | **5×** (0.00 at 3×) | **5×** (0.00 at 3×) |

Clean-data S1A still clears ≥0.95 at ≥3×. Expect weaker law sensitivity under registered noise.
