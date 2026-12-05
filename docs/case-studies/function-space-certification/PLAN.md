# Pre-registered plan: sampled admissibility audit and function-space certification

This file is the protocol for the case study. The sections through
"Reproduction gate" were written before any comparison was run. Those rules
are not rewritten after the fact. The reproduction gate is closed as a
failure in the section "Reproduction gate closed". It is not a pass. The
comparison under "Interpretation rules" was never run, because that gate
stopped it. The comparison that will be run is "Comparison registered after
the gate closed". That section, including its anchor and its allowances, was
written before that comparison. A later run does not retune it. If a run
cannot follow a setting, the report records a deviation and the reason.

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

## Reproduction gate closed

Status: closed. Result: fail. This is not a pass, and it is not reopened.

The gate above asked `format(x, ".3e")` to equal the published strings
`1.105e-01`, `1.061e-05`, and `5.515e-02`. The run of the authors' script at
the locked commit produced:

| Quantity | Script value | `format(x, ".3e")` | Published text | Gate |
| --- | --- | --- | --- | --- |
| `L^∞` upper | `0.1104413443254636` | `1.104e-01` | `1.105e-01` | fail |
| `L^∞` width | `1.0602764969169787e-05` | `1.060e-05` | `1.061e-05` | fail |
| `L^2` upper | `0.055146223677556644` | `5.515e-02` | `5.515e-02` | match |

Facts, and only these:

- The quadrature matches the paper. Section 3.3 and Table 8 specify `2^{25}` cells. The script uses that grid. The run's `coverage.residual.leaf_count` is `33554432`, which is `2^{25}`.
- The raw values agree with the published entries to within one unit in the fourth significant figure. The `L^2` upper bound matches under round-to-nearest. The `L^∞` upper bound and the `L^∞` width match the published strings only if they are rounded up.
- Neither the paper nor the repository documents a rounding convention. The table entries are literals in the paper. The script writes full-precision JSON. No table formatter, and no rounding rule that applies to this tanh residual, was found. Quadrature does not explain the last-digit gap, because the quadrature already matches.

The `L^2` width was not in the script output (`residual_l2_upper` only), so that optional check was not applied. `roundoff_enclosed` is `false`. The script does not enclose floating-point roundoff. `peak_gib` is `0.0` because the script's timer records CUDA memory only; this machine ran on CPU.

## Deviation: comparison anchor

Recorded before the comparison below is run.

The comparison does not use the published table strings as the anchor. It uses the certificate computed with the authors' released code.

Reason, up front: the published values are rounded to four significant figures (steps of `1e-4`), which is coarser than the certified interval width (`~1.06e-5`), so they cannot anchor an interval check. The certificate computed with the authors' released code comes from the authors' own code and checkpoint at the paper's quadrature, and it agrees with the published entries to the fourth significant figure.

That certificate is:

| Item | Value |
| --- | --- |
| Commit | `37e934e27391857f101d8ea3e202fd6576a08db9` |
| Checkpoint | `models/poisson_1d/solution.pt` |
| Checkpoint SHA-256 | `8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6` |
| Quadrature | `2^{25}` (`33554432` leaves) |
| `L^∞` upper | `0.1104413443254636` |
| `L^∞` width, as stated for this anchor | `1.0602765e-05` |
| `L^∞` interval used for the check | `[0.11043074156049443, 0.1104413443254636]` |
| Exact interval length stored by the script | `1.0602764969169787e-05` |
| `L^2` upper | `0.055146223677556644` |
| Floating-point roundoff | not enclosed (`roundoff_enclosed: false`) |

The interval check uses the script's stored endpoints. They are the ends of the certificate computed with the authors' released code. The stated width `1.0602765e-05` is the width recorded with this anchor; subtracting that decimal from the upper end differs from the stored lower end by less than `4e-14`. The check does not widen the interval to the rounded width.

This object is the certificate computed with the authors' released code. It is not renamed into a published certificate. The published strings remain the table entries that failed the gate.

## Comparison registered after the gate closed

Written before any residual of this comparison is computed. The earlier
interpretation rules are left as they were. They are not the rules of this
run.

The forcing is the fixed forcing of that certificate, `a0`. The field `u` is
the continuum output of the operator that certificate covers: the midpoint of
the value enclosure at half-width zero, from `certify()` with the same
arguments as `scripts/poisson_1d_residual.py` (`Method("ibp", "gaussian")`,
`moment_order=16`, `derivatives=2`, `FourierGrid((2**25,), float64)`).
Discrete `FNO.forward` is a different operator and is not the field in this
comparison.

### Methods

Moju's standard method. `ResidualEngine` with `Laws.poisson_equation`,
`epsilon = 1`, and `law_implied_audits` left at its default. The state carries
`x`, `phi = u`, and `source = a0`. The Laplacian is filled by Moju, not
supplied. Call settings: `auto_path_b_derivatives` is a `PathBGridConfig`
with `spatial_dimension=1`, `fd_order=4`, `periodic=False`,
`diff_method="fd"`, `boundary_closure="matching"`, and `fill_law_fd=True`.
Scoring is the default: term-balance `scale_k`, weighted norms, and the
95th-percentile safeguard. Arrays are float64 (`jax_enable_x64` on). The
residual Moju returns is `ρ = ∂_{xx} u + a = −r`. Norms use `|ρ|`.

Deviation, recorded before the run: `fill_law_fd=True` is required. Setting
the grid config alone does not fill a law Laplacian. That is how the auditor
gates the fill. `periodic=False` is Moju's usual setting; periodicity is not
inferred. The Poisson problem in the paper is Dirichlet, and the Fourier
operator is periodic. The one-sided end stencils are part of what this
comparison measures.

Exact reference. Moju's finite difference is not the paper's derivative. The
paper propagates interval bounds through the layers with Gaussian quadrature.
The reference here is spectral differentiation of the same samples. On a grid
of `N` nodes, take the real FFT of `u`, divide by `N` to get amplitudes, set
every mode with amplitude `≤ 1e-12` to zero, and multiply the retained
coefficients by `(2 π i k)^2`. Then `ρ = u_xx + a0`. This is the second
derivative of that trigonometric polynomial. It is not an enclosure, and it
is not the paper's layerwise bound.

### Grids

Nodes are `x_i = i/N` for `i = 0…N−1`. The right endpoint is omitted. Spacing
is `1/N`.

- Usual sample points: `N = 64`, the training grid.
- Dense grid: `N = 65536`.

The dense grid is the one used for the interval check. Its spacing was chosen
so that a uniform-grid maximum of a function with `‖f''‖_∞ ≤ 268.27320355694707`
misses the continuous maximum by at most `(h^2/8)` times that bound, which is
`7.807777832406197e-09`. That is below the certified interval width. The
curvature bound is `‖u^{(4)}‖_∞ + ‖a0''‖_∞` from the same spectral cutoff on
4096 samples of `u` (`‖u^{(4)}‖_∞ = 149.83795074387479`) plus the exact second
derivative of `a0` (`118.4352528130723`). It was computed to choose the grid.
It is not a residual result.

`L^∞` is `max |ρ|`. `L^2` is the rectangle rule `sqrt(mean(ρ^2))` on that
grid. On the dense grid the retained trigonometric residual has modes far
below `N/2`, so this rectangle rule equals the continuous `L^2` of that
trigonometric residual.

### Finite-difference allowance

Stated before any comparison residual is computed. The allowance is for
Moju's order-4 second derivative. It is not a slack added to rule (i).

The interior stencil is `(-1, 16, -30, 16, -1) / (12 h^2)` on nodes
`i = 2…N−3`. Its leading error is `−(h^4/90) u^{(6)}`, so the constant is
`1/90`. Nodes `i = 0, 1` and `i = N−2, N−1` use a 6-point Fornberg stencil
(`boundary_order + deriv_order = 6`, two rows at each end). The leading
`h^4 u^{(6)}` coefficient at the endpoint, from the same Taylor count
`Σ w_s s^6 / 720`, is `−137/180`. The next inward boundary row is `13/180`.
The full-grid constant is `137/180`.

`M6 = 250345.59700487857`. It is the maximum of the spectral sixth derivative
of `u` sampled at 4096 nodes, with the same amplitude cutoff `1e-12` (modes
`k = 0…27` kept). An uncutoff sixth derivative of those samples is roundoff
amplified by `(π N)^6` and is not used. `‖u‖_∞` on those samples is
`0.028616319497798304`.

Roundoff of the stencil, float64 machine epsilon `2^{-52}`: the sum of
absolute index-space weights is `160/3` at the endpoint and `16/3` in the
interior. The roundoff term is that sum, times `h^{-2}`, times `2^{-52}`,
times `‖u‖_∞`.

The allowance at spacing `h` is the leading truncation plus that roundoff.
The next Taylor term is not included.

| Grid | Full-grid allowance | Interior allowance | Sampling bound on the maximum |
| --- | --- | --- | --- |
| 64 | `1.1357117624369001e-02` | `1.6579733770057280e-04` | `8.18704844839316e-03` |
| 256 | `4.4363762923956203e-05` | `6.4764807076934186e-07` | `5.116905280245725e-04` |
| 1024 | `1.7365120915841016e-07` | `2.5654013001133641e-09` | `3.198065800153578e-05` |
| 4096 | `6.3624888230746156e-09` | `5.7843747755852541e-10` | `1.9987911250959863e-06` |
| 65536 | `1.4555012868692725e-06` | `1.4555012780479521e-07` | `7.807777832406197e-09` |

At `N = 65536` the full-grid allowance is roundoff of the endpoint stencil.
At `N = 64` it is truncation of that stencil, and it is much wider than the
certified interval. That is a property of the usual grid, recorded here so
it is not mistaken for a later adjustment.

### Rules

(i) Interval check. On the dense grid only, the exact-reference `L^∞` must
lie inside `[0.11043074156049443, 0.1104413443254636]`, and the
exact-reference `L^2` must be `≤ 0.055146223677556644`. No slack is added.
The certificate does not enclose roundoff, and this check does not add a
roundoff allowance. If either comparison fails, stop. Treat it as a setup or
definition mismatch, investigate that, and do not continue to rules (ii),
(iii), (iv), or the robustness tube.

(ii) Moju accuracy. Report the distance of Moju's standard `L^∞` from the
certified interval (zero when it lies inside) and the one-sided `L^2`
excess `max(0, L^2_Moju − L^2 upper)`, on the usual grid and on the dense
grid. Also report the nodewise `max |ρ_Moju − ρ_exact|` on the full grid and
on the interior nodes. The derivative allowance is met when the full-grid
nodewise maximum is `≤` the full-grid allowance and the interior nodewise
maximum is `≤` the interior allowance, at that grid's spacing. The distance
from the certified interval is within what the allowance can explain when it
is `≤` the full-grid allowance plus the sampling bound on the maximum. The
sampling bound is not derivative error. A miss that the allowance does not
explain is reported as unfavourable to the finite-difference audit. It does
not, by itself, stop the study.

(iii) Coverage. Using Moju's standard residual, report
`max|ρ|` on the usual grid divided by `max|ρ|` on the dense grid, the
location of the dense-grid maximum, and the distance from that location to
the nearest usual node. Also report the same location for the exact
reference, so a stencil can be seen moving the worst point.

(iv) Resolution consistency. The same continuum output is audited with
Moju's standard method at `N ∈ {64, 256, 1024, 4096}`. The verdict is stable
when `overall_admissibility_level` is the same string at all four
resolutions. A different string is an unstable verdict. It is a result. It
does not stop the study.

### Robustness tube

Run only after rule (i) passes. Any failure of rule (i) skips this part.

The checkpoint is `models/poisson_1d/robustness.pt`, SHA-256
`b581d53f6a798f892922a33963f565bcb262de53f4118536b0ae8378e79fe654` (ReLU).
The tube is the robustness input set of radius `1e-3` with the derivative
limits in Appendix H.4, equations (68)–(70). The output bounds are the
function-space IBP certificate from the authors' `certify()` on that
checkpoint: `WitnessSearch(length=1, eps=0.001, full_resolution=2^{20},
grid_resolution=64)`, `InputSet` with those limits, `Method("ibp",
"gaussian")`, `chunk_size=64`.

Deviation, recorded before the run: function-space CROWN is not computed.
Table 1 times that CROWN certificate at 1833.87 s and 18.699 GiB on an
NVIDIA B300. This study has no NVIDIA GPU and does not spend on a cloud
machine. IBP is the output enclosure the authors' robustness script computes
first. It is a valid bound and a looser one. The script does not enclose
floating-point roundoff; the same is expected of this IBP call, and the
report says what the run records.

Samples, fixed before the run:

- `N = 322` inputs inside the Fourier witness family: the 66 extremes
  `±e_b`, plus 256 draws from the authors' `sample_ball`, generator seed `0`.
- Adversarial search budget: 2 starts and 20 projected steps, step size
  `0.05`. One start is the centre `c = 0`. The other is the `sample_ball`
  draw with the largest output-bound violation on the check nodes, or, if
  every draw is inside, the draw closest to a bound. The objective is the
  maximum of `u − upper` and `lower − u` on the 64 training nodes. After
  each step, `c` is projected onto `∑|c_b| ≤ 1`. The search may use the
  discrete FNO only to propose coefficients. A coefficient is then accepted
  or rejected by the continuum output, not by the discrete forward.

Every checked continuum output must lie in the IBP cell bounds of the cells
that contain the check nodes. The check nodes are the 64 training nodes and
the 1024 nodes `i/1024`. A violation at any checked node, on any of the 322
samples or on any accepted adversarial state, stops the study. Nodes that
were not checked are not claimed.

Moju's tier on the tube uses the standard method at `N = 64` on the continuum
output of each of the 322 samples and of the two final adversarial states.
The tier is stable across the tube when those 324 strings are identical.
