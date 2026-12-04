# Pre-registered plan: sampled admissibility audit and function-space certification

This file is the protocol for the case study. It was written before any comparison
was run. Rules and settings below are not to be changed after results are seen.
If a run cannot follow a setting, the report records a deviation and the reason.
It does not retune the rule.

## Positioning

Moju is an architecture-agnostic, sampled admissibility audit of the outputs a
surrogate actually produces. Hsiang, George, and Anandkumar give formal
worst-case bounds for supported architectures. This study treats Moju as a
practical complement to that certificate. It does not call a Moju tier a
certificate, and it does not claim anything about their method beyond the paper
and this reproduction.

## Source lock

- Paper: Ryan Hsiang, Robert Joseph George, and Anima Anandkumar,
  "Function-Space Certification for Neural Operators", arXiv:2611.09038 (2026).
  HTML text used for the tables below:
  <https://arxiv.org/html/2611.09038>.
- Code, checkpoints, and training scripts:
  <https://github.com/neuraloperator/function-space-certification-no>,
  commit `37e934e27391857f101d8ea3e202fd6576a08db9` (default branch `main`
  at the time of this plan).
- Local clone, not vendored into this repository:
  the sibling directory `function-space-certification-no`.
- Checkpoint under test: `models/poisson_1d/solution.pt`.
  SHA-256 `8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6`.
- Licence: the repository code is MIT (Copyright 2026 NeuralOperator): use,
  modification, and redistribution are permitted if the copyright and
  permission notices travel with substantial copies. The README says
  third-party code, model weights, and datasets keep their own terms. This
  checkpoint is produced by the repository's own `training/residual_models.py`
  and has no separate licence file. The study uses it locally and does not
  copy the weight file into this repository. The NVIDIA SFNO weights are not
  used.

## Why this model

The smallest released checkpoint with a published PDE-residual certificate is
the 1D Poisson tanh FNO (393 parameters). Table 5 of the paper separates it
from the larger ReLU robustness checkpoint (`models/poisson_1d/robustness.pt`,
8 channels, 24 modes). Confirmed `model_config` in `solution.pt`:

| Item | Value |
| --- | --- |
| Architecture | Fourier neural operator, one Fourier layer, linear skip, channel ratio 2 |
| Hidden channels | 4 |
| Modes | 32 |
| Activation | tanh |
| Positional embedding | none |
| Training grid | 64 |
| Domain | [0, 1], Dirichlet boundary for the PDE |
| Parameters | 393 |

Moju already implements this residual as `Laws.poisson_equation`
(`phi_laplacian + source/epsilon`). No new law is added. Poisson has no
law-linked implied constitutive row, so the overall tier is the law tier.

Other released residual certificates (1D Helmholtz, 2D Poisson, Burgers, KS)
are larger or need a law Moju does not ship (Helmholtz is shipped, but the
Poisson checkpoint is the smaller model; KS needs a fourth derivative and a
rollout). They are out of scope.

## What the paper certifies, and what this comparison uses

Architectures the paper's verifier supports, from the paper and the code:
continuum and grid FNO layers (pointwise lift and project, spectral
convolution, local linear skip, ReLU / tanh / exact GELU / identity, optional
normalisation) and, separately, a spherical FNO for a regional maximum. This
study runs only the 1D Poisson residual script.

Input sets in the paper:

- Residual and solution-error certificates fix one forcing. The 1D Poisson
  script passes `inputs=forcing` with no `epsilon`. The certified input is the
  singleton `{a0}`.
- Robustness certificates use a pointwise tube of radius `ε = 10^{-3}` around
  `a0`, plus derivative bounds, on a different checkpoint (`robustness.pt`,
  ReLU). That certificate bounds output width, not the PDE residual.
- KS rollout and the SFNO temperature certificate use `ε = 0`.

Certified quantities and norms, Table 2 and sections 3.2–3.5. "Width" is the
gap between the certified upper and lower ends. Tightness statements are the
paper's, not ours.

| Quantity | Norm | Published upper bound (1D Poisson tanh) | Published width | Paper's tightness remark |
| --- | --- | --- | --- | --- |
| Output range under the robustness tube | pointwise bound width, then the max over the domain | Table 1, ReLU model, not this checkpoint | — | best empirical gaps below 10×; Helmholtz function-space gap 1.37× |
| PDE residual `‖−∂_{xx} u_θ − a‖` | `L^∞` on [0, 1] | `1.105×10^{-1}` | `1.061×10^{-5}` | true residual lies in an interval of width about `10^{-3}` or smaller; 1D Poisson width is `10^{-5}` |
| PDE residual `‖−∂_{xx} u_θ − a‖` | `L^2` on [0, 1] | `5.515×10^{-2}` | `1.451×10^{-5}` | same |
| Solution error `‖u_θ − u‖` | `L^∞` and `L^2` | `1.623×10^{-2}` and `8.011×10^{-3}` | `1.325×10^{-6}` and `1.469×10^{-6}` | 1D Poisson tracks the reference error; other PDEs are loose because the stability constants are worst-case |
| KS rollout residual | spatial `L^∞` and `L^2` at each step | figure only; not used here | relative gap `< 4%` (`L^∞`) and `< 15%` (`L^2`) over 25 steps | widths stay narrow while the residual jumps |
| SFNO regional maximum temperature | pointwise max over California | `47.240 °C` | `0.0396 °C` | not a residual certificate |

The like-for-like comparison uses only the two residual rows for this
checkpoint. Solution-error, robustness, rollout, and weather certificates are
context, not rows in the results table.

### Centre input

From `scripts/poisson_1d_residual.py` and Appendix H.4, equation (67), with
`L = 1`:

```text
a0(x) = sin(2 π x) + (1/2) cos(4 π x),    x in [0, 1]
```

### Perturbation set that the residual certificate does not cover

Appendix H.4, equations (68)–(70), and `scripts/_shared/inputs.py` define the
robustness input set. It is recorded here because the sampling plan below
uses that same family as a separate probe. It is not the set certified by
Table 2.

```text
|a(x) − a0(x)| ≤ ε = 10^{-3}
|a'(x)| ≤ M_a = 4.008 π
|a''(x)| ≤ K_a = 12.256 π^2
```

The probe stays inside the paper's Fourier witness family, which is a subset
of that set: `B = 33` terms (constant, and sine and cosine for modes
`m = 1…16`), mode `m` scaled by `min(1, 4/m)`, coefficients on the L1 ball
`∑|c_b| ≤ 1`, perturbation `ε ∑ c_b φ_b`.

## Like-for-like residual

Paper residual, `lean_no.quantities.Residual.evaluate` for `pde="poisson"`:

```text
r(x) = −∂_{xx} u_θ(x) − a(x)
```

Norms on `[0, 1]`: `‖r‖_∞ = max |r|`, and `‖r‖_2 = (∫ r(x)^2 dx)^{1/2}`.
The published numbers are certified upper bounds on those norms for the
continuum operator at quadrature resolution `2^{25}`.

Moju law: `Laws.poisson_equation(phi_laplacian, source, epsilon)` returns
`phi_laplacian + source/epsilon`. With `phi_laplacian = ∂_{xx} u`,
`source = a`, and `epsilon = 1`,

```text
ρ = ∂_{xx} u + a = −r
```

Absolute values, squares, the RMS Moju scores, and both norms agree for `ρ`
and `r`. The report states this sign relation. A pure sign flip is not a
definition mismatch.

### How derivatives are computed

1. Certificate. Function-space interval bound propagation through the FNO
   layers, including second derivatives, with Gaussian quadrature
   (`Method("ibp", "gaussian")`, `moment_order=16`, `derivatives=2`) on
   `FourierGrid((2**25,), dtype=float64)`. The script's `residual_bound`
   turns those enclosures into `L^∞` and `L^2` upper bounds. The script
   forces MPS onto CPU. This machine has no NVIDIA GPU; CPU is the intended
   device here.
2. Like-for-like samples. After that same certification object exists, sample
   locations are queried with zero half-width. The sample value of `∂_{xx} u`
   is the midpoint of the returned second-derivative enclosure. Those values
   are passed into Moju as a supplied Laplacian. This is the residual the
   soundness rule uses.
3. Moju's usual audit. The sampled field `u` is differentiated by Moju Path B:
   `auto_path_b_derivatives=True`, `PathBGridConfig(fd_order=4, periodic=False,
   diff_method="fd", boundary_closure="matching")`. Order 4 is Moju's default.
   `periodic=False` because the Poisson problem is Dirichlet on a closed
   interval, and Moju does not infer periodicity. This column is what a user
   gets from grid values alone. It is reported separately and is not the
   soundness gate: a finite-difference residual can differ from the layerwise
   derivative by truncation error.

The field `u` for both Moju columns, on the centre input, is the midpoint of
the certified value enclosure at the sample nodes (the continuum operator the
certificate talks about). Discrete neural-operator FFT evaluations are used
only for the perturbation probe and the resolution sweep, where a user would
change the grid of the released `FNO.forward`. Those sweeps are not compared
to Table 2 under the soundness rule.

## Sampling plan

Soundness samples (centre input only):

- Usual Moju points: the training grid, `x_i = i/64` for `i = 0…63`
  (`periodic_grid` in their data generator). `N_grid = 64`.
- Dense grid: `x_i = i/4096` for `i = 0…4095`. `N_dense = 4096`.
- Both grids are evaluated with the supplied layer derivative and with Moju's
  order-4 finite difference.

Probe inside the Fourier witness family (not a Table 2 soundness test):

- Centre `c = 0`, already covered above.
- Extreme points of that family: the `66` signed basis vectors `±e_b`.
- `N = 4030` additional random members so that extremes plus random members
  equal the paper's witness budget of `4096` (`WitnessSearch.mc_samples`).
  Draw with their `sample_ball` (exponential magnitudes normalised to sum to
  1, random signs, radius `U^{1/B}`), `torch.Generator` seed `0`.
- Adversarial search, kept inside the same L1 ball: projected gradient ascent
  on the discrete FNO. Two starts (`c = 0`, and the native-grid sample with
  the largest finite-difference `‖ρ‖_∞`). Each start runs 40 steps with step
  size `0.05`. The objective is the smooth `L^2` norm of
  `∂_{xx} u + a` on 256 nodes, with `∂_{xx}` a torch 4th-order stencil used
  only inside the search. After each step, `c` is projected onto `∑|c_b| ≤ 1`.
  The winner is then re-audited with Moju; the torch stencil is not the
  reported residual.
- Probe audits use `FNO.forward` at the native 64-point grid and at the
  4096-point grid, then Moju's order-4 finite difference. They do not each
  receive a `2^{25}` certificate.

`L^2` on a uniform grid that omits the right endpoint uses the rectangle rule
`sqrt(sum(ρ^2) / N)`, which is the periodic trapezoid on spacing `1/N`.

## Evaluation

For every soundness row, Moju is called with `law_implied_audits` left at its
default (`True`). Poisson adds no implied row. The tier is
`report["overall_admissibility_level"]` from `audit(engine.log)` with default
scoring (term-balance `scale_k`, weighted norms, 95th-percentile safeguard).
No scale is hand-set.

Rows that must appear:

| Row id | Input | Grid | Derivative |
| --- | --- | --- | --- |
| `centre_native_layer` | `a0` | 64 | certified enclosure midpoint, supplied to Moju |
| `centre_dense_layer` | `a0` | 4096 | same |
| `centre_native_fd` | `a0` | 64 | Moju finite difference, order 4 |
| `centre_dense_fd` | `a0` | 4096 | Moju finite difference, order 4 |

## Interpretation rules

(i) Soundness. On `centre_native_layer` and `centre_dense_layer`, every sample
`|ρ|` must be `≤` the reproduced `L^∞` upper bound, and the rectangle-rule
`‖ρ‖_2` must be `≤` the reproduced `L^2` upper bound. Absolute slack for
roundoff is `10^{-8}`. Any larger excess stops the study. The report says
whether the investigation points at our setup, their code, or a definition
mismatch, and it does not continue into the other conclusions. Finite-difference
rows and perturbation-probe rows are not part of this gate.

(ii) Tightness. For each soundness row, report
`(reproduced L^∞ upper bound) / (max |ρ| on that row)`.
Also report the `L^2` analogue
`(reproduced L^2 upper bound) / (rectangle-rule ‖ρ‖_2)`.
The primary ratio is the `L^∞` one. A ratio near 1 is a tight bound relative
to the samples we drew. A large ratio means the samples did not reach the
certified worst case, the bound is loose, or both. The ratio is not a
statement that Moju certified anything.

(iii) Coverage. Compare the native 64-point grid with the 4096-point grid,
separately for layer derivatives and for finite differences:
`max|ρ|_native / max|ρ|_dense`, the argmax location on the dense grid, and
the distance from that location to the nearest native node. This measures how
close Moju's usual nodes get to the denser worst case. It is not a proof about
all unsampled points. The certificate, not the dense grid, is the domain-wide
statement.

(iv) Verdict consistency. The certified residual bound is a single number for
`a0`. It cannot by itself rank several bounds. Consistency is therefore judged
on the resolution sweep below: if two resolutions have different tiers, the
resolution with the larger finite-difference `max|ρ|` must not receive the
better tier. Identical tiers satisfy the rule whether or not `max|ρ|` moves.
The perturbation probe is reported, and it is not used for this rule, because
those inputs have no residual certificate.

## Resolution consistency

Evaluate the released discrete `FNO.forward` on `a0` at `N ∈ {32, 64, 128, 256}`
and run the same Moju finite-difference audit at each `N` (`fd_order=4`,
`periodic=False`, default scoring).

A stable verdict means the overall admissibility level string is the same at
all four resolutions. A change of tier is an unstable verdict. It is a result,
not a soundness failure, and it does not stop the study. Rule (iv) then says
whether the tier movement agrees with the movement of `max|ρ|`.

## Reproduction gate

Run `python -m scripts.poisson_1d_residual` from the locked clone, unchanged.
The run passes only if all four reproduced quantities, formatted with three
digits after the decimal in scientific notation (`format(x, ".3e")`), equal:

| Quantity | Required text |
| --- | --- |
| `L^∞` upper | `1.105e-01` |
| `L^∞` width (upper minus lower) | `1.061e-05` |
| `L^2` upper | `5.515e-02` |
| `L^2` width, if the script reports a lower `L^2` end | `1.451e-05` |

The script's `report()` exposes `residual_linf_interval` and
`residual_l2_upper`. The `L^∞` width is the interval length. The published
`L^2` width is checked only if the script returns a lower `L^2` end; if it
does not, the report says the `L^2` width was not in the script output and
still checks the three quantities that are. A failed gate stops the study
before the comparison. Coarser quadrature tried while checking that the CPU
path runs is not this gate and is not a result.

## Figures the report will include

1. `figures/residual_profile_centre.png` — `|ρ(x)|` on the dense layer-derivative
   grid, the native-grid samples, and a horizontal line at the reproduced
   `L^∞` upper bound.
2. `figures/resolution_consistency.png` — finite-difference `max|ρ|` and the
   Moju tier at `N = 32, 64, 128, 256`.

Scripts that produce the numbers and the figures live next to this plan and
are added with the report, after the runs. They do not change Moju's library
API.
