# Case study v2 report: Moju 2.5.0 vs function-space certification

Cross-check of open-source Moju (`moju==2.5.0` from PyPI) against the open-source certifier of Hsiang, George, Anandkumar, *Function-Space Certification for Neural Operators*, arXiv:2611.09038 (2026); code https://github.com/neuraloperator/function-space-certification-no. Moju is a sampled admissibility audit of outputs a surrogate produces; the paper gives formal worst-case bounds. Moju is a practical complement, never “certification.” Rules were frozen in `PLAN.md` before comparison runs.

**Summary.** On the released 1D Burgers model, Moju’s overall implied-ν tier is **Non-Admissible** at every planned grid. Under the pre-registered rule (iii), the certificate **supports** that verdict: at every identifiable point on every grid, the certified implied-ν interval **excludes** the declared `ν = 0.01` (includes it at **0** points). Containment (rule i) **fails on the usual coarse grids** `16×17` and `64×64` because the frozen FD allowance is uncontrolled there (`fraction_contained` recorded as `0`); it **passes** on `256×128` and `1024×256` (`fraction_contained = 1` after allowance). Identifiability (rule ii): **no** false-identifiable points; about half the nodes are over-cautious relative to the unboundedness test. Limits: one 1D Burgers model; interval arithmetic is conservative (enclosures combined without correlation); finite-difference second derivatives become float64 roundoff-limited above about `N = 1 024` (Moju issue #46). Helmholtz residual certificate recorded; Burgers paper residual at `(16384, 4096)` not completed within the four-hour CPU budget; implied-ν enclosures use a `DerivativeField` at `(64, 32)`.

---

## Environment

See `environment.md` and `pip-freeze.txt`. Moju 2.5.0 from PyPI. Certifier commit `37e934e27391857f101d8ea3e202fd6576a08db9`.

| Checkpoint | SHA-256 |
| --- | --- |
| `burgers_1d/solution.pt` | `9cae654da9f939836d5848dd4b898e161602fe4ed3bb67335d2d769d11061e58` |
| `poisson_1d/solution.pt` | `8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6` |
| `helmholtz_1d/solution.pt` | `8d5b1d63b6d6b72f90b9e3f967236093077799f2ac0fd86ba397a85358ea41b1` |

---

## Headline: Burgers implied viscosity

### Moju as shipped

Registry entry `burgers_equation` → `kinematic_viscosity_from_re` with `implied_nu_burgers_equation`. For 1D fields the last-axis LSQ is the pointwise quotient `ν̃ = (u_t + u u_x) / u_xx`. Identifiability defaults: term fraction and fit quality `0.1`; row floor fraction `0.05` and count `8`. Path B: order-4 FD in space and time, `boundary_closure="matching"`, spatial `periodic=True`, leading time axis, `weighted_norms=False` (recorded). Declared catalog viscosity `U L / Re = 0.01`.

### Certified interval

At each node, `ν_cert ∈ (u_t + u·u_x) / u_xx` by interval arithmetic on enclosures from the authors’ `DerivativeField` (`Method("ibp","gaussian",strategy="taylor_cell")`, resolution `(64, 32)`). Sound but conservative (no correlation). Unbounded only if `0 ∈ u_xx`.

### Allowances

Frozen in `results/allowances.json` from Cole–Hopf norms on `1024×256` before Moju interpretation. Quotient propagation is uncontrolled (`null`) at `16×17` and `64×64`; finite at `256×128` (`≈12.55`) and `1024×256` (`≈0.767`).

### Results (`results/burgers_implied.json`)

Containment and excess are the recorded comparison values (unchanged). Counts of whether the certified interval contains the point `ν = 0.01`, and width/distance distributions, are report descriptives in `results/report_descriptives.json` (same method; not a rule change).

| Grid | Identifiable | Contained (w/ allowance) | Worst excess | Allowance | False-ID | Over-cautious | Includes ν=0.01 | Excludes ν=0.01 | Moju tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16×17 (usual) | 131/272 | **0 (fail; allowance uncontrolled)** | 1.098 | null | 0 | 141 | 0 | 131 | Non-Admissible |
| 64×64 | 1910/4096 | **0 (fail; allowance uncontrolled)** | 0.962 | null | 0 | 2186 | 0 | 1910 | Non-Admissible |
| 256×128 | 15567/32768 | **1.0** | 0.114 | 12.55 | 0 | 17201 | 0 | 15567 | Non-Admissible |
| 1024×256 | 124329/262144 | **1.0** | 0.017 | 0.767 | 0 | 137815 | 0 | 124329 | Non-Admissible |

**(i) Containment.** Every planned grid, including Moju’s usual coarse grid `16×17`:

| Grid | Fraction contained | Worst excess |
| --- | ---: | ---: |
| 16×17 | 0 (allowance uncontrolled) | 1.097716239604833 |
| 64×64 | 0 (allowance uncontrolled) | 0.9624761262447665 |
| 256×128 | 1.0 | 0.11373502554821396 |
| 1024×256 | 1.0 | 0.016796821187156197 |

The two coarsest grids **fail** the containment check under the frozen allowance (quotient propagation uncontrolled). The two finer grids pass with every identifiable Moju ν̃ inside the certified interval after allowance. Raw worst excess shrinks with refinement.

**(ii) Identifiability.** No false-identifiable points. The certificate never went unbounded on these samples, so Moju’s not-identifiable set is entirely **over-cautious** relative to the unboundedness test (about 52% of nodes). A merely wide finite certified interval was not treated as unidentifiable.

Descriptive only (rule (ii) result above stands): certified interval width relative to declared `ν = 0.01`, i.e. `(upper − lower) / 0.01`.

| Grid | Identifiable: median rel. width | Over-cautious: median rel. width | Identifiable: p95 | Over-cautious: p95 |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 1.65×10⁻⁷ | 2.70×10⁻⁶ | 6.55×10⁻⁶ | 2.20×10⁻⁴ |
| 64×64 | 1.65×10⁻⁷ | 2.31×10⁻⁶ | 1.82×10⁻⁵ | 1.37×10⁻⁴ |
| 256×128 | 1.73×10⁻⁷ | 2.22×10⁻⁶ | 1.95×10⁻⁵ | 1.36×10⁻⁴ |
| 1024×256 | 1.73×10⁻⁷ | 2.23×10⁻⁶ | 1.95×10⁻⁵ | 1.34×10⁻⁴ |

Over-cautious medians are about an order of magnitude wider than identifiable medians; both remain ≪ 1 relative to `ν = 0.01` at the median. Over-cautious tails are heavier (max relative width up to ~10¹–10⁴ on fine grids from near-singular denominators that still do not contain zero).

**(iii) Verdict.** Moju’s overall tier is Non-Admissible on every grid. At identifiable points with a finite certified interval:

| Grid | Includes declared ν = 0.01 | Excludes declared ν = 0.01 |
| --- | ---: | ---: |
| 16×17 | 0 | 131 |
| 64×64 | 0 | 1910 |
| 256×128 | 0 | 15567 |
| 1024×256 | 0 | 124329 |

Under the pre-registered rule (iii), the certificate **supports** Moju’s Non-Admissible verdict: it never places `0.01` inside the implied-ν interval at an identifiable node, so it does not contradict Non-Admissible and is not inconclusive on that pointwise test.

Relative distance of the certified interval from `0.01` (0 if `0.01` lies in the interval; otherwise the gap divided by `0.01`), on identifiable points:

| Grid | Median | p75 | p95 | Mean |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 0.126 | 0.369 | 5.29 | 1.71 |
| 64×64 | 0.089 | 0.505 | 6.71 | 1.45 |
| 256×128 | 0.095 | 0.632 | 7.37 | 1.50 |
| 1024×256 | 0.096 | 0.631 | 7.29 | 1.49 |

Median relative gap is about `0.09–0.13` (roughly 9–13% of declared ν). The upper tail is long (p95 of order 5–7). For context only, the pre-registered ±100% band `[0, 0.02]` is still intersected at many identifiable nodes (recorded `n_cert_hits_declared_band`); that band test is coarser than containing the point `0.01` and does not weaken the support for Non-Admissible above.

### Figure

![Burgers implied ν](figures/burgers_implied_nu.png)

Panel (a) Moju ν̃ on identifiable nodes (`256×128` subsample). Panel (b) certified interval width. Panel (c) Moju identifiable mask. Same figure: `figures/burgers_implied_nu.pdf`, `.svg`, and `.png` at 300 dpi.

---

## Numerical foundation: residual certificates

Certificates recomputed with the authors’ released code (paper quadrature `2^25` for Poisson and Helmholtz).

| Case | `L^∞` interval | `L^2` upper | seconds |
| --- | --- | --- | ---: |
| Poisson | `[0.11043074156049443, 0.1104413443254636]` | `0.055146223677556644` | 176 |
| Helmholtz | `[0.282685352238696, 0.28327280934501864]` | `0.11764573584984712` | 176 |

Published table values remain four-significant-figure roundings and are not used as interval anchors.

### Poisson Moju residual (`results/poisson_foundation.json`)

Point values at quadrature `2^16` (deviation). Spectral reference and Moju order-4 FD, `periodic=False`, `boundary_closure="matching"`.

| N | Spectral `L^∞` | Inside cert. interval | Moju `L^∞` | Moju tier |
| ---: | ---: | --- | ---: | --- |
| 64 | 0.10997384961171824 | no (below) | 0.10999624086542426 | High |
| 256 | 0.11041747363050403 | no (below) | 0.11041765932085768 | High |
| 1024 | 0.11043603533638618 | **yes** | 0.11043604265581619 | High |

Exact `L^2` ≤ certified `L^2` upper at every listed N. Resolution consistency: Poisson overall tier stable at High Admissibility. Burgers implied-ν tier stable at Non-Admissible.

### Burgers paper residual

Not completed: paper grid `(16384, 4096)` exceeds the four-hour CPU budget on this machine. Derivative-field certificates for implied ν used `(64, 32)` as recorded in `PLAN.md`.

---

## Source files

- Plan: `PLAN.md`
- Results: `results/`
- Scripts: `scripts/`
- Figures: `figures/`

## Appendix: archived Moju 2.4.2 study

The earlier case study on Moju 2.4.2 remains in the repository at `docs/case-studies/function-space-certification/` as an archived record. This v2 study does not build on its results or conclusions.
