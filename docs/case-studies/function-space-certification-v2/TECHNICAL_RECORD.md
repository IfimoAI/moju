Full technical record for the case study in REPORT.md.

# Case study v2 report: Moju 2.5.0 vs function-space certification

Cross-check of open-source Moju (`moju==2.5.0` from PyPI) against the open-source certifier of Hsiang, George, Anandkumar, *Function-Space Certification for Neural Operators*, arXiv:2611.09038 (2026); code https://github.com/neuraloperator/function-space-certification-no. Moju is a sampled admissibility audit of outputs a surrogate produces; the paper gives formal worst-case bounds. Moju is a practical complement, never “certification.” Rules were frozen in `PLAN.md` before comparison runs.

**Summary.** Moju recovers a **governing parameter** (viscosity) **inferred pointwise from the field and compared with its declared value** for this **laminar** 1D Burgers case; that implied ν is a coefficient of the Burgers equation, not a turbulence or eddy viscosity (`implied_*` APIs unchanged). Moju’s implied ν agrees with the certified values (median relative difference about `5×10⁻⁵` on `1024×256`, 99.9% of stored identifiable points within 10%); no false-identifiable points, although this test was not exercised: the certificate was bounded at every point on every grid, so there was no point where Moju could have been falsely confident. Under the pre-registered rule (iii) (certified interval intersects `[0, 0.02]`, `δ = 0.01`), the certificate confirms **real departures** from the declared viscosity — including negative implied viscosity — so Moju’s overall **Non-Admissible** tier is consistent with the certificate, not an artifact of Moju alone. Coarse grids are inaccurate; Moju is over-cautious at about half the points. Limits: one 1D Burgers model; interval arithmetic is conservative (enclosures combined without correlation); finite-difference second derivatives become float64 roundoff-limited above about `N = 1 024` (Moju issue #46). Burgers paper residual at `(16384, 4096)` not completed within the four-hour CPU budget; implied-ν enclosures use a `DerivativeField` at `(64, 32)`.

**Lessons.** Allowances should have been stated relative to `ν` and per point, not as a single absolute bound.

---

## Environment

See `environment.md` and `pip-freeze.txt`. Moju 2.5.0 from PyPI. Certifier commit `37e934e27391857f101d8ea3e202fd6576a08db9`.

| Checkpoint | SHA-256 |
| --- | --- |
| `burgers_1d/solution.pt` | `9cae654da9f939836d5848dd4b898e161602fe4ed3bb67335d2d769d11061e58` |

---

## Headline: Burgers governing viscosity (implied ν)

### Moju as shipped

Registry entry `burgers_equation` → `kinematic_viscosity_from_re` with `implied_nu_burgers_equation`. For 1D fields the last-axis LSQ is the pointwise quotient `ν̃ = (u_t + u u_x) / u_xx` (laminar Burgers viscosity as a governing coefficient). Identifiability defaults: term fraction and fit quality `0.1`; row floor fraction `0.05` and count `8`. Path B: order-4 FD in space and time, `boundary_closure="matching"`, spatial `periodic=True`, leading time axis, `weighted_norms=False` (recorded). Declared catalog viscosity `U L / Re = 0.01`.

### Certified interval

At each node, `ν_cert ∈ (u_t + u·u_x) / u_xx` by interval arithmetic on enclosures from the authors’ `DerivativeField` (`Method("ibp","gaussian",strategy="taylor_cell")`, resolution `(64, 32)`). Sound but conservative (no correlation). Unbounded only if `0 ∈ u_xx`.

### Allowances

Frozen in `results/allowances.json` from Cole–Hopf norms on `1024×256` before Moju interpretation. Quotient propagation is uncontrolled (`null`) at `16×17` and `64×64`; finite absolute allowances at `256×128` (`≈12.55`) and `1024×256` (`≈0.767`).

### Results (`results/burgers_implied.json`)

Recorded comparison values are unchanged. Accuracy statistics below for Figure 2 use the **stored** arrays (full field for `16×17` and `64×64`; subsampled for the two finer grids). Negative-ν fractions are on all identifiable points of each planned grid.

| Grid | Identifiable | Contained (w/ allowance) | Worst excess | Allowance | False-ID | Over-cautious | Band compatible | Band excludes | Moju tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16×17 (usual) | 131/272 | **0 (fail; allowance uncontrolled)** | 1.098 | null | 0 | 141 | 111 | 20 | Non-Admissible |
| 64×64 | 1910/4096 | **0 (fail; allowance uncontrolled)** | 0.962 | null | 0 | 2186 | 1520 | 390 | Non-Admissible |
| 256×128 | 15567/32768 | **1.0** | 0.114 | 12.55 | 0 | 17201 | 12109 | 3458 | Non-Admissible |
| 1024×256 | 124329/262144 | **1.0** | 0.017 | 0.767 | 0 | 137815 | 96625 | 27704 | Non-Admissible |

**(i) Containment.** Every planned grid, including Moju’s usual coarse grid `16×17`:

| Grid | Fraction contained | Worst excess | Worst excess / ν |
| --- | ---: | ---: | ---: |
| 16×17 | 0 (allowance uncontrolled) | 1.097716239604833 | ~110× |
| 64×64 | 0 (allowance uncontrolled) | 0.9624761262447665 | ~96× |
| 256×128 | 1.0 | 0.11373502554821396 | **11.4×** |
| 1024×256 | 1.0 | 0.016796821187156197 | **1.7×** |

The frozen allowances on the two finer grids are **absolute** (`≈12.55` at `256×128` and `≈0.767` at `1024×256`) against declared `ν = 0.01`. Those absolute bounds are larger than the raw worst excesses, so the recorded containment **passes** (`fraction_contained = 1`) do **not** discriminate: the test would pass for any Moju ν̃ that far from the certified interval. The recorded result stands; describe it as a non-discriminating pass under absolute allowances. Raw worst excess relative to `ν` is about **11.4×** (`256×128`) and **1.7×** (`1024×256`). The two coarsest grids **fail** because the allowance is uncontrolled there (`fraction_contained` recorded as `0`).

Descriptive accuracy (Figure 2; relative difference `|ν̃ − ν_cert,mid| / |ν_cert,mid|` on stored identifiable points):

| Grid | Points (stored) | Median | 90th percentile | Fraction within 10% |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 131 (full) | 0.897 | 11.5 | 8.4% |
| 64×64 | 1910 (full) | 0.0251 | 0.142 | 84.1% |
| 256×128 | 7802 (subsample) | `8.42×10⁻⁴` | 0.0108 | 98.7% |
| 1024×256 | 7760 (subsample) | `5.15×10⁻⁵` | `6.60×10⁻⁴` | 99.9% |

**(ii) Identifiability.** No false-identifiable points. The certificate never went unbounded on these samples, so Moju’s not-identifiable set is entirely **over-cautious** relative to the unboundedness test (about 52% of nodes). A merely wide finite certified interval was not treated as unidentifiable.

Descriptive only (rule (ii) result above stands): certified interval width relative to declared `ν = 0.01`, i.e. `(upper − lower) / 0.01`.

| Grid | Identifiable: median rel. width | Over-cautious: median rel. width | Identifiable: p95 | Over-cautious: p95 |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 1.65×10⁻⁷ | 2.70×10⁻⁶ | 6.55×10⁻⁶ | 2.20×10⁻⁴ |
| 64×64 | 1.65×10⁻⁷ | 2.31×10⁻⁶ | 1.82×10⁻⁵ | 1.37×10⁻⁴ |
| 256×128 | 1.73×10⁻⁷ | 2.22×10⁻⁶ | 1.95×10⁻⁵ | 1.36×10⁻⁴ |
| 1024×256 | 1.73×10⁻⁷ | 2.23×10⁻⁶ | 1.95×10⁻⁵ | 1.34×10⁻⁴ |

Over-cautious medians are about an order of magnitude wider than identifiable medians; both remain ≪ 1 relative to `ν = 0.01` at the median. Over-cautious tails are heavier (max relative width up to ~10¹–10⁴ on fine grids from near-singular denominators that still do not contain zero).

**(iii) Verdict (pre-registered).** Moju’s overall tier is **Non-Admissible** on every grid. The pre-registered test is whether the certified implied-ν interval intersects `[0, 0.02]` (`δ = 0.01` around declared `ν = 0.01`). Recorded counts on identifiable points (`n_cert_hits_declared_band` = compatible; `n_cert_excludes_declared` = excludes the band):

| Grid | Compatible (intersects `[0, 0.02]`) | Fraction | Excludes `[0, 0.02]` | Fraction |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 111 | 84.7% | 20 | 15.3% |
| 64×64 | 1520 | 79.6% | 390 | 20.4% |
| 256×128 | 12109 | 77.8% | 3458 | 22.2% |
| 1024×256 | 96625 | 77.7% | 27704 | 22.3% |

On the finest grid, about **78%** of identifiable certified intervals still meet the ±100% band, while about **22%** exclude it entirely. That excluding share is a certified constitutive departure from the declared viscosity, so Moju’s **Non-Admissible** overall verdict is **supported** by the certificate: the departures are real, not a Moju-only artifact. The majority of points remaining band-compatible does not overturn Non-Admissible; the pre-registered check asks whether the certificate allows consistency with Moju’s scored deviation, and here a substantial identifiable set is incompatible with the declared band.

Among identifiable points, the fraction with **negative** implied ν:

| Grid | Moju `ν̃ < 0` | Fraction | Certified interval entirely `< 0` | Fraction |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 21 | 16.0% | 11 | 8.4% |
| 64×64 | 233 | 12.2% | 226 | 11.8% |
| 256×128 | 2010 | 12.9% | 2011 | 12.9% |
| 1024×256 | 16010 | 12.9% | 16010 | 12.9% |

Negative implied viscosity is therefore a shared Moju–certificate feature on a non-negligible identifiable set (~13% on the fine grids).

Descriptive only (not the rule (iii) result): whether the certified interval contains the exact point `ν = 0.01`.

| Grid | Contains `0.01` | Excludes `0.01` |
| --- | ---: | ---: |
| 16×17 | 0 | 131 |
| 64×64 | 0 | 1910 |
| 256×128 | 0 | 15567 |
| 1024×256 | 0 | 124329 |

Relative distance of the certified interval from `0.01` (0 if `0.01` lies in the interval; otherwise the gap divided by `0.01`), on identifiable points (`results/report_descriptives.json`):

| Grid | Median | p75 | p95 | Mean |
| --- | ---: | ---: | ---: | ---: |
| 16×17 | 0.126 | 0.369 | 5.29 | 1.71 |
| 64×64 | 0.089 | 0.505 | 6.71 | 1.45 |
| 256×128 | 0.095 | 0.632 | 7.37 | 1.50 |
| 1024×256 | 0.096 | 0.631 | 7.29 | 1.49 |

### Figures

**Figure 1.** Relative deviation from declared `ν = 0.01` at the `1024×256` **stored subsample** (every 8th `x`-node, every 2nd `t`-node). Grey = Moju not identifiable; colour = relative deviation on a symmetric-log scale. Panel (a) Moju estimate of the governing viscosity (implied ν); panel (b) midpoint of the certified range for that same quantity.

![Burgers implied ν](figures/burgers_implied_nu.png)

Same figure: `figures/burgers_implied_nu.pdf`, `.svg`, and `.png` at 300 dpi.

**Figure 2.** Moju vs certified implied ν on identifiable points. Points are the **stored** arrays: full grids for `16×17` and `64×64`; stored subsamples for `256×128` and `1024×256`. Panel (a) scatter of relative deviations; panel (b) median and 90th-percentile relative difference from the certified midpoint, with fraction within 10%.

![Burgers implied ν accuracy](figures/burgers_implied_nu_accuracy.png)

Same figure: `figures/burgers_implied_nu_accuracy.pdf`, `.svg`, and `.png` at 300 dpi.

**Figure 3.** Certified interval width at identifiable vs over-cautious points on the `1024×256` **stored subsample**.

![Burgers implied ν identifiability](figures/burgers_implied_nu_identifiability.png)

Same figure: `figures/burgers_implied_nu_identifiability.pdf`, `.svg`, and `.png` at 300 dpi.

### Do Moju and the certificate flag the same drifting points? (descriptive, not pre-registered)

Among points Moju marks identifiable, a point **drifts** when `|ν − 0.01| / 0.01` exceeds a threshold, judged separately for Moju’s estimate and the certified midpoint. The comparison covers **only** Moju-identifiable points (about half the nodes), uses the **stored subsample** for the fine grids, and was done **after** the pre-registered analysis (`results/drift_agreement_descriptives.json`).

At a **10%** threshold on `1024×256` (7 760 stored identifiable points): agreement **99.9%**, Cohen’s **κ = 0.998** (3 798 both drift, 3 955 both within 10%, 2 Moju only, 5 certificate only). Same-direction fraction **0.999**. On `256×128` (7 802 points): agreement **99.2%**, **κ = 0.985** (3 813 both drift, 3 929 both within 10%, 29 Moju only, 31 certificate only); same-direction fraction **0.993**. Agreement stays high across thresholds from **0.1%** to **1 000%** (Figure 5).

**Figure 4.** Confusion matrix at a 10% drift threshold on the `1024×256` stored identifiable subsample (Moju vs certified midpoint).

![Burgers implied ν drift confusion](figures/burgers_implied_nu_drift_confusion.png)

Same figure: `figures/burgers_implied_nu_drift_confusion.pdf`, `.svg`, and `.png` at 300 dpi.

**Figure 5.** Cohen’s κ between Moju and the certified midpoint vs drift threshold on stored identifiable points (`256×128` and `1024×256`).

![Burgers implied ν drift thresholds](figures/burgers_implied_nu_drift_thresholds.png)

Same figure: `figures/burgers_implied_nu_drift_thresholds.pdf`, `.svg`, and `.png` at 300 dpi.

---

## Limitation: Burgers paper residual

Not completed: the paper residual grid `(16384, 4096)` exceeds the four-hour CPU budget on this machine. Derivative-field certificates for implied ν used `(64, 32)` as recorded in `PLAN.md`.

---

## Source files

- Plan: `PLAN.md`
- Results: `results/`
- Scripts: `scripts/`
- Figures: `figures/`

## Appendix: archived Moju 2.4.2 study

The earlier case study on Moju 2.4.2 remains in the repository at `docs/case-studies/function-space-certification/` as an archived record. This v2 study does not build on its results or conclusions.
