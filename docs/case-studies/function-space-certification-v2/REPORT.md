# Case study v2 report: Moju 2.5.0 vs function-space certification

Cross-check of open-source Moju (`moju==2.5.0` from PyPI) against the open-source certifier of Hsiang, George, Anandkumar, *Function-Space Certification for Neural Operators*, arXiv:2611.09038 (2026); code https://github.com/neuraloperator/function-space-certification-no. Moju is a sampled admissibility audit of outputs a surrogate produces; the paper gives formal worst-case bounds. Moju is a practical complement, never “certification.” Rules were frozen in `PLAN.md` before comparison runs.

**Summary.** On the released 1D Burgers model (`ν = 0.01`), Moju’s shipped implied-viscosity row returns a per-point ν̃ from an LSQ projection of `(u_t + u·u_x)` onto `u_xx`. Against certified intervals of the same quotient built from continuum derivative enclosures: there were **no false-identifiable points** (Moju never returned a finite ν̃ where the certificate’s `u_xx` interval contained zero — in this run the certificate was finite at every sample). Moju masks about half the nodes as not identifiable while the certificate still returns a finite interval (**over-cautious** relative to the unboundedness test). On grids where the pre-frozen FD allowance is defined (`256×128`, `1024×256`), every identifiable Moju ν̃ lies inside the certified interval after allowance (`fraction_contained = 1`). Moju’s overall admissibility tier on the Burgers implied row is **Non-Admissible** at every planned grid. The secondary Poisson residual foundation recovers the dense-grid pattern that the spectral `L^∞` residual enters the certificate computed with the authors’ released code at `N = 1024`, while coarser grids sit below the interval by sampling; Moju’s Poisson tier stays High Admissibility across `{64, 256, 1024}`.

**Limits.** One Burgers model and one Poisson model (Helmholtz residual certificate recorded; Helmholtz Moju residual table not expanded). Burgers paper residual at `(16384, 4096)` was not completed within the four-hour CPU budget; implied-ν enclosures use a `DerivativeField` at `(64, 32)` (recorded deviation). Pointwise Poisson samples use quadrature `2^16`. No CROWN robustness tube was run. No contact with the authors.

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

| Grid | Identifiable | Contained (w/ allowance) | Worst excess | False-ID | Over-cautious | Unbounded cert | Hits ν=0.01±0.01 | Excludes 0.01 band | Median ‖ν̃−0.01‖/0.01 | Moju tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16×17 | 131/272 | n/a (allowance null) | 1.098 | 0 | 141 | 0 | 111 | 20 | 0.804 | Non-Admissible |
| 64×64 | 1910/4096 | n/a (allowance null) | 0.962 | 0 | 2186 | 0 | 1520 | 390 | 0.100 | Non-Admissible |
| 256×128 | 15567/32768 | **1.0** | 0.114 | 0 | 17201 | 0 | 12109 | 3458 | 0.095 | Non-Admissible |
| 1024×256 | 124329/262144 | **1.0** | 0.017 | 0 | 137815 | 0 | 96625 | 27704 | 0.096 | Non-Admissible |

**(i) Containment.** Where the allowance is defined, every identifiable Moju ν̃ lies inside the certified interval after allowance. Raw worst excess shrinks with refinement. Coarse grids are reported as allowance-uncontrolled, not as a retuned pass.

**(ii) Identifiability.** No false-identifiable points. The certificate never went unbounded on these samples, so Moju’s not-identifiable set is entirely **over-cautious** relative to the unboundedness test (about 52% of nodes). A merely wide finite certified interval was not treated as unidentifiable.

**(iii) Verdict.** Moju’s overall tier is Non-Admissible on every grid. Certified intervals often still intersect the pre-stated band `[0, 0.02]` around declared `ν = 0.01` on identifiable nodes, but a substantial minority of identifiable nodes have certified intervals that exclude that band. Moju’s median relative deviation from `0.01` is about `0.1` on the finer grids. The Non-Admissible tier is therefore not contradicted by the certificate on those excluding nodes; it is also stricter than “interval meets the ±0.01 band” on the nodes where the band is hit.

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
