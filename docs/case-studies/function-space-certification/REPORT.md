# Report: sampled audit and function-space certification

Moju's dense-grid `L^∞` residual lies inside the ~`1.06e-5`-wide interval of the certificate computed with the authors' released code. On Moju's usual 64-point grid it recovers 0.996 of the dense-grid maximum and sits `4.35e-4` below the interval, comparable to exact (spectral) derivatives on the same grid (`4.57e-4`), so that gap is sampling, not differentiation. The tier is stable across resolutions and across the IBP robustness tube. The pre-set pointwise derivative allowance was missed (boundary `3.26e-6` vs `1.46e-6`; interior `1.13e-6` vs `1.46e-7`) and stands as a recorded miss.

Limits. The comparison is one 1D Poisson model. The reproduction gate is closed as a failure, for the reasons recorded below. The robustness tube used IBP bounds only; CROWN was not run. Point values in the tube used quadrature `2^{16}`.

The reproduction gate is closed. The result is a failure. It is not a pass.

The quadrature matches the paper: `2^{25}` cells, and the run's leaf count is
`33554432`. The raw values agree with the published table entries to within
one unit in the fourth significant figure. Under round-to-nearest
(`format(x, ".3e")`) the `L^2` upper bound matches `5.515e-02`. The `L^∞`
upper bound and the `L^∞` width match the published strings `1.105e-01` and
`1.061e-05` only if they are rounded up; round-to-nearest produces `1.104e-01`
and `1.060e-05`. Neither the paper nor the repository documents a rounding
convention. The table entries are literals. The script writes full-precision
JSON. Quadrature does not explain the last digit, because the quadrature
already matches.

The comparison below does not use those table strings as an interval. It uses
the certificate computed with the authors' released code.

Reason, before any comparison result: the published values are rounded to four
significant figures (steps of `1e-4`), which is coarser than the certified
interval width (`~1.06e-5`), so they cannot anchor an interval check. The
certificate computed with the authors' released code comes from the authors'
own code and checkpoint at the paper's quadrature, and it agrees with the
published entries to the fourth significant figure. The script does not
enclose floating-point roundoff (`roundoff_enclosed` is false).

That certificate is commit `37e934e27391857f101d8ea3e202fd6576a08db9`,
checkpoint SHA-256
`8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6`,
quadrature `2^{25}`, `L^∞` interval
`[0.11043074156049443, 0.1104413443254636]`
(upper `0.1104413443254636`, width `1.0602765e-05`),
and `L^2` upper bound `0.055146223677556644`.

Moju is an architecture-agnostic, sampled admissibility audit of the outputs
a surrogate actually produces. The paper gives formal worst-case bounds for
supported architectures. A Moju tier in this report is not a certificate.

## What was compared

The forcing is the fixed `a0` of that certificate. The field is the continuum
output of the operator the certificate covers (value-enclosure midpoints at
half-width zero). Two derivatives of that same field are compared.

- Moju's standard method: `Laws.poisson_equation` with `epsilon = 1`, so
  `ρ = ∂_{xx} u + a = −r`. The Laplacian is Moju's order-4 finite difference,
  `periodic=False`, boundary closure `matching`, with `fill_law_fd=True`.
  `periodic=False` is Moju's usual setting. The law Laplacian is filled only
  when that flag is set.
- Exact reference: spectral differentiation. Modes of the samples whose
  amplitude is at most `1e-12` are dropped, and the retained coefficients are
  multiplied by `(2 π i k)^2`. This is not the paper's method. The paper
  propagates interval bounds through the layers with Gaussian quadrature.

Usual nodes are `x_i = i/64`. The dense grid is `N = 65536`, chosen so that
the sampling error of a smooth maximum is below the interval width. `L^∞` is
`max |ρ|`. `L^2` is `sqrt(mean(ρ^2))`.

The finite-difference allowances were fixed in `PLAN.md` before these
residuals were computed. They are the leading truncation of the order-4
stencil, using `‖u^{(6)}‖_∞ = 250345.59700487857`, plus a float64 roundoff
term. They are not slack on the interval check.

## Closed gate

| Quantity | Script value | `format(x, ".3e")` | Published text | Gate |
| --- | --- | --- | --- | --- |
| `L^∞` upper | 0.1104413443254636 | `1.104e-01` | `1.105e-01` | fail |
| `L^∞` width | 1.0602764969169787×10^{-5} | `1.060e-05` | `1.061e-05` | fail |
| `L^2` upper | 0.055146223677556644 | `5.515e-02` | `5.515e-02` | match |

The `L^2` width was not in the script output, so that optional check was not
applied. The run took 209.8 s on CPU. `peak_gib` is 0 because the timer
records CUDA memory only.

## Comparison

| Grid | Derivative | `L^∞` | Where the `L^∞` sits | `L^2` | Nodewise `max \|ρ_Moju − ρ_exact\|` |
| --- | --- | --- | --- | --- | --- |
| 65536 | spectral reference | 0.11043603533636348 | inside the interval | 0.05513897223829329 | — |
| 64 | spectral reference | 0.10997384961171824 | 4.57×10^{-4} below | 0.05513897223829479 | — |
| 64 | Moju finite difference | 0.10999624086541815 | 4.35×10^{-4} below | 0.05511360539837065 | full 3.63×10^{-3} (right endpoint); interior 1.35×10^{-4} |
| 65536 | Moju finite difference | 0.11043641538816268 | inside the interval | 0.0551389690699967 | full 3.26×10^{-6} (right endpoint); interior 1.13×10^{-6} |

Both `L^2` values are under the `L^2` upper bound. The `L^2` excess is zero
on every row.

Allowances those Moju rows were judged against:

| Grid | Full-grid allowance | Interior allowance | Sampling bound on the maximum |
| --- | --- | --- | --- |
| 64 | 1.14×10^{-2} | 1.66×10^{-4} | 8.19×10^{-3} |
| 65536 | 1.46×10^{-6} | 1.46×10^{-7} | 7.81×10^{-9} |

![Residual field](figures/residual_field.png)

ρ is the Poisson residual; the curves are `|ρ(x)|` for the fixed forcing. Panel (a) is the domain. Open circles are the spectral reference at the 64-point nodes, drawn on Moju's filled squares. Panel (b) is the peak, and the band there is the `L^∞` interval of the certificate computed with the authors' released code. It is an interval for the maximum, not a pointwise envelope. In panel (a) the dense lines are the recorded 65,536-point residuals, drawn at every 32nd node; in panel (b) they are recomputed with the same method and drawn at every node in the window, used only after their maxima matched the recorded values. The note marks the two boundary nodes where Moju and the spectral reference differ (issue #46). Axes are dimensionless. The same figure is `figures/residual_field.pdf`, `figures/residual_field.svg`, and `figures/residual_field.png` at 300 dpi.

### Rule (i)

Passed. On the dense grid the spectral `L^∞` lies inside
`[0.11043074156049443, 0.1104413443254636]`, about `5.3×10^{-6}` from each
end. The spectral `L^2`, `0.05513897223829329`, is under
`0.055146223677556644`. The study continued. No slack was added. This does
not enclose roundoff, and the certificate does not either.

### Rule (ii)

On the usual grid the derivative allowance is met. The full-grid nodewise
gap is `3.63×10^{-3}`, against `1.14×10^{-2}`, and it sits on the right
endpoint. The interior gap is `1.35×10^{-4}`, against `1.66×10^{-4}`. The
usual-grid `L^∞` is `4.35×10^{-4}` below the certified interval. That
distance is within the allowance plus the sampling bound. A 64-point audit
does not land on the interval. The miss is allowed by the rule that was
written down, and it is still a miss.

On the dense grid the `L^∞` is inside the interval and the `L^2` excess is
zero. The nodewise allowance is not met. The full-grid gap is `3.26×10^{-6}`
against `1.46×10^{-6}`, at the right endpoint `x = 65535/65536`. The interior
gap is `1.13×10^{-6}` against `1.46×10^{-7}`, at `x = 0.9912872314453125`,
which is outside the two-point boundary band. That is unfavourable to Moju's
standard derivative on this grid: the pointwise second derivative does not
stay inside the allowance, even though the maximum of `|ρ|` does stay inside
the certified interval. Comparing the same finite difference with the
spectral derivative of the uncutoff samples still leaves an interior gap of
`6.35×10^{-7}`, so the Fourier cutoff is not the whole of the miss. The
allowance was not changed.

### Rule (iii)

Moju's usual-grid maximum is `0.9960` of its dense-grid maximum. The dense
worst point is at `x = 0.1981658935546875`. The nearest usual node is
`x = 0.203125`, a distance of `4.96×10^{-3}` (about a third of the training
spacing). The spectral worst point is at `x = 0.1982421875`, `7.63×10^{-5}`
to the right of Moju's. On this smooth residual the usual nodes get close to
the dense worst case, and the non-periodic stencil moves the reported
location by a few dense-grid spacings. That is not a statement about every
other forcing.

### Rule (iv)

The stability criterion, fixed beforehand, is an identical
`overall_admissibility_level` at `N = 64, 256, 1024, 4096`. The verdict is
stable. Every resolution is `High Admissibility`.

| `N` | Moju `L^∞` | Score | Tier |
| --- | --- | --- | --- |
| 64 | 0.10999624086541815 | 0.9843 | High Admissibility |
| 256 | 0.11041765932075948 | 0.9920 | High Admissibility |
| 1024 | 0.11043604265432028 | 0.9960 | High Admissibility |
| 4096 | 0.11043604236994414 | 0.9980 | High Admissibility |

Two facts cut against reading that tier as a measurement of the residual.
The certified residual is about `0.110`, and the tier is the top tier at
every resolution, including the grids whose `L^∞` is still below the
certified interval (`N = 64` and `N = 256`). As the grid is refined and the
measured `L^∞` settles on the certified value, the score rises, from `0.984`
to `0.998`. The tier does not get worse as the residual is resolved.

## Robustness tube

Run only because rule (i) passed. The checkpoint is
`models/poisson_1d/robustness.pt`, SHA-256
`b581d53f6a798f892922a33963f565bcb262de53f4118536b0ae8378e79fe654`.
The output bounds are the function-space IBP certificate from the authors'
`certify()` at quadrature `2^{20}`, radius `1e-3`. The run's maximum cell
width is `0.005361359732085874`. `roundoff_enclosed` is false. Function-space
CROWN was not computed. Table 1 times that CROWN bound at 1833.87 s and
18.699 GiB on an NVIDIA B300. This machine has no NVIDIA GPU. IBP is a valid
bound and a looser one. Passing it does not say anything about the tighter
CROWN bound.

Deviation, required by the machine: each input's continuum value was
certified at quadrature `2^{16}`, not `2^{20}`. One exact-input certification
at `2^{20}` took 162 s, which is about 14 hours for 322 inputs. At `2^{16}`
the value-enclosure width on `a0` is about `1.0×10^{-4}`, and midpoints moved
by at most `2.85×10^{-6}` from `2^{16}` to `2^{18}`. A node counts as a
violation when the enclosure midpoint lies outside the intersection of the
two cells that meet there.

`N = 322`: 66 extremes and 256 `sample_ball` draws, seed 0. Adversarial
budget: 2 starts, 20 projected steps, step `0.05`. Check nodes: `i/1024`,
which include the 64 training nodes. No checked midpoint left the cell
bounds, on the samples or on any accepted search state. The closest sample
was `1.503×10^{-3}` inside. It was the first extreme. Both searches stayed
about `1.52×10^{-3}` inside, and the discrete objective moved by less than
`3×10^{-9}` over 20 steps. The budget did not push the output toward the
bound. Points that were not checked are not claimed.

Moju's standard audit at `N = 64` on those 322 continuum outputs and the two
final search states returned one tier for all 324: `Moderate Admissibility`.
The tier is stable across this tube. It is a different checkpoint from the
residual model, and the level is not High.

## Source

Ryan Hsiang, Robert Joseph George, and Anima Anandkumar.
"Function-Space Certification for Neural Operators."
arXiv:2611.09038, 2026. https://arxiv.org/abs/2611.09038

Code: https://github.com/neuraloperator/function-space-certification-no
commit `37e934e27391857f101d8ea3e202fd6576a08db9`.

The protocol is `PLAN.md`. The raw residual script output is
`results/upstream_summary.json`. The closed gate record is
`results/comparison.json`. This comparison is
`results/registered_comparison.json`.
