# Report: sampled audit and function-space certification

The comparison was not run. The pre-registered reproduction gate failed, and
the plan says that failure stops the study. Rules (i) through (iv) were not
evaluated. No figure was produced.

Moju is an architecture-agnostic, sampled admissibility audit of the outputs a
surrogate actually produces. The paper gives formal worst-case bounds for
supported architectures. Nothing below treats a Moju tier as a certificate.

## Preparation

### What the paper certifies

Source: Ryan Hsiang, Robert Joseph George, and Anima Anandkumar,
"Function-Space Certification for Neural Operators", arXiv:2611.09038 (2026),
and the repository named below. Architectures covered by their verifier are
Fourier neural operators (pointwise lift and projection, spectral convolution,
local linear skip, ReLU, tanh, exact GELU, or identity, and optional
normalisation), in the continuum and on a fixed grid, plus a spherical Fourier
neural operator when the question is a regional maximum.

Input sets:

- Residual and solution-error certificates use one fixed forcing. They do not
  propagate an input neighbourhood. The 1D Poisson residual script passes the
  forcing function with no perturbation radius.
- Robustness certificates use a pointwise tube of radius `10^{-3}` around a
  nominal forcing, with derivative bounds in one dimension. Those certificates
  bound the width of the output, on a separate ReLU checkpoint. They are not
  residual certificates.
- The Kuramoto–Sivashinsky rollout and the weather regional-maximum
  certificate use a single input (`ε = 0`).

Certified quantities, the norm, and the tightness the paper reports:

| Quantity | Norm | Where it is stated | Tightness the paper reports |
| --- | --- | --- | --- |
| Output range under the robustness tube | pointwise bound width, then the maximum over the domain | Table 1 | Best empirical gaps below 10×. Helmholtz function-space gap 1.37×. |
| PDE residual | `L^∞` and, except Burgers, `L^2` on the domain. Burgers is reported in `L^2` only | Table 2(a) | The true residual lies in an interval whose width is about `10^{-3}` or smaller. 1D Poisson widths are about `10^{-5}`. |
| Solution error `‖u_θ − u‖` | `L^∞` and `L^2`, Burgers in `L^2` only | Table 2(b) | 1D Poisson tracks the reference error. Helmholtz, 2D Poisson, and Burgers are much looser. The paper attributes that gap to worst-case stability constants, not to a loose residual enclosure. |
| Rollout residual of the KS equation | spatial `L^∞` and `L^2` at each of 25 steps | Figure 4 | Relative gap between upper and lower ends stays under 4% (`L^∞`) and 15% (`L^2`) while the residual itself jumps from about 10 to about `10^5`. |
| Regional maximum 2 m temperature | maximum over a latitude–longitude rectangle | Section 3.5 | Upper bound `47.240 °C`, interval width `0.0396 °C`. Not a residual certificate. |

Published 1D Poisson residual bounds, Table 2(a), tanh checkpoint:
`L^∞` upper `1.105×10^{-1}`, width `1.061×10^{-5}`;
`L^2` upper `5.515×10^{-2}`, width `1.451×10^{-5}`.

### Licence

The repository code is MIT, copyright 2026 NeuralOperator. That licence
permits use, modification, and redistribution of the software and its
documentation, provided the copyright and permission notices stay with
substantial copies. The README adds that third-party code, model weights, and
datasets keep their own terms. The checkpoint used here is written by the
repository's own training script and has no separate licence file. It was used
locally and is not copied into this repository. The spherical weather model
was not used. That is enough for a local reproduction. Redistribution of the
weights is not part of this study.

### Choice

The smallest released checkpoint with a published PDE-residual bound is
`models/poisson_1d/solution.pt`: one Fourier layer, 4 hidden channels, 32
modes, tanh, no positional embedding, 393 parameters, training grid 64,
domain `[0, 1]` with a Dirichlet Poisson problem. The forcing in the residual
script is

```text
a0(x) = sin(2 π x) + 0.5 cos(4 π x)
```

Moju already has this residual as `Laws.poisson_equation`. No law was added.
The larger ReLU robustness checkpoint, Helmholtz, 2D Poisson, Burgers, and the
KS rollout were left out. Helmholtz would also have used an existing Moju law,
and it is the same width as this model (4 channels, 32 modes, one layer); the
Poisson file is the smaller checkpoint (18 KB versus the Helmholtz file) and
the cheapest residual script in the paper (about 29 s and 2 GiB on their GPU).

### Environment

The clone is commit `37e934e27391857f101d8ea3e202fd6576a08db9`, installed with
`uv sync --frozen --group dev` on Python 3.12. CPU only. The machine has no
NVIDIA GPU. The residual script sends MPS to CPU, so a GPU is not required by
the script. The run finished on CPU in 209.8 s. The script's `peak_gib` is
`0.0` because its timer records CUDA allocations only.

## Reproduction

Command, unchanged: `python -m scripts.poisson_1d_residual`.

Checkpoint SHA-256
`8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6`,
the same digest locked in `PLAN.md`. Quadrature resolution `2^{25}`
(33,554,432 cells). `roundoff_enclosed` is false.

| Quantity | Raw value | `format(x, ".3e")` | Gate |
| --- | --- | --- | --- |
| `L^∞` lower | 0.11043074156049443 |  | not a separate gate |
| `L^∞` upper | 0.1104413443254636 | `1.104e-01` | required `1.105e-01`. Fail |
| `L^∞` width | 1.0602764969169787×10^{-5} | `1.060e-05` | required `1.061e-05`. Fail |
| `L^2` upper | 0.055146223677556644 | `5.515e-02` | required `5.515e-02`. Pass |
| `L^2` width | not returned (`residual_l2_lower` absent) |  | not applied, as the plan allows |

The `L^2` upper matches the table at the published precision. The `L^∞`
interval is shifted down by about `5.87×10^{-5}` relative to an upper end of
`1.105×10^{-1}`. The width is close to the published width (about 0.07%
relative) but does not survive the three-digit scientific format the plan
required. `0.110441` rounds to `1.104×10^{-1}`, not to `1.105×10^{-1}`, so
this is not a halfway-rounding accident.

The gate was not relaxed. `scripts/compare_moju.py` stops on this result
before any Moju call. That stop was executed. `scripts/plot_results.py` was
not run. There is no comparison table, no tightness ratio, no tier, and no
resolution sweep.

The run used their frozen dependency lock, their script, and the checkpoint
hashed before the run. The remaining difference is between this CPU execution
and the GPU run behind Table 2, or between this commit and whatever build
produced the table. Their output does not enclose floating-point roundoff.
This note does not decide which of those is the source. It does not treat the
reproduced interval as the published bound.

## Rules that were not applied

(i) Soundness was not tested. No sampled residual was compared with a bound.

(ii) Tightness was not computed.

(iii) Coverage of Moju's usual nodes against a dense grid was not computed.

(iv) Verdict consistency across resolutions was not computed. Whether a Moju
tier would track the certified bound is unanswered, including any answer that
would be unfavourable to Moju.

## Citation

Ryan Hsiang, Robert Joseph George, and Anima Anandkumar.
"Function-Space Certification for Neural Operators."
arXiv:2611.09038, 2026. https://arxiv.org/abs/2611.09038

Code, checkpoints, and training scripts:
https://github.com/neuraloperator/function-space-certification-no
commit `37e934e27391857f101d8ea3e202fd6576a08db9`.

The raw script output is `results/upstream_summary.json`. The gate decision is
`results/comparison.json`.
