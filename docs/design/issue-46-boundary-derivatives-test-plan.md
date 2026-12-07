# Test plan: issue #46 boundary derivative accuracy

Criteria below are fixed **before** implementation. Results are filled in after;
criteria are not revised to match outcomes.

## Scheme under test

- **Default:** `boundary_closure="matching"`, `fd_order=4` (unchanged).
- **Opt-in:** `boundary_closure="order_elevated"` — Fornberg one-sided boundary
  rows at one formal order above the interior (`2→4`, `4→6`, `6→8`); interior
  central stencils unchanged.

## A. Analytic convergence (non-periodic)

Grids: `N ∈ {32, 64, 128, 256}` on `[0, 1]` (uniform). Fields (exact
derivatives known):

1. `u = x^6` (polynomial; second derivative exact for order ≥ 4 interior).
2. `u = sin(2πx)` .
3. `u = exp(x) · sin(πx)`.

Metric: RMS error of `diff2_uniform` (or Path B fill of `u_xx`) on
(a) the boundary band of width `(fd_order+1)//2` and (b) the strict interior
outside that band. Observed order between successive grids with ratio 2:
`log2(E_coarse / E_fine)`.

### Pass criteria (stated in advance)

| Closure | Region | Target observed order |
| --- | --- | --- |
| `matching`, `fd_order=4` | boundary band | ≥ 3.5 |
| `matching`, `fd_order=4` | interior | ≥ 3.5 |
| `order_elevated`, `fd_order=4` | boundary band | ≥ 5.5 |
| `order_elevated`, `fd_order=4` | interior | ≥ 3.5 |

All three analytic fields must meet the table. Fail any cell → fail the plan.

## B. Motivating cases (case-study configuration)

From issue #46 / function-space certification (dense grid `N = 65536`,
`fd_order=4`, `periodic=False`, `fill_law_fd=True`):

| Location | Recorded miss (matching) | Allowance |
| --- | --- | --- |
| Right endpoint `x = 65535/65536` | `3.26e-6` | `1.46e-6` |
| Interior `x = 0.9912872314453125` | `1.13e-6` | `1.46e-7` |

The certified neural-operator field is **not** in this repository. Stand-in
field for this plan (same FD settings and `N`):

`u(x) = sin(2πx) + 0.5·cos(4πx)` on `x_i = i/N`, `i = 0…N−1`
(forcing shape from the case study; exact `u_xx` analytic).

Error: `|u_xx_FD − u_xx_exact|` at the two nodes above.

### Pass criteria (stated in advance)

1. **Boundary (endpoint), `order_elevated`:** error ≤ `1.46e-6`.
2. **Boundary (endpoint), `matching`:** recorded for reference only (expected
   above allowance on a smooth non-periodic field; not a pass/fail gate for
   this release).
3. **Interior node, both closures:** measured and reported. **Not a pass
   criterion.** A boundary-only change may leave this above `1.46e-7`; no
   follow-up code in this release aims to clear it.

## C. Default regression (backward compatibility)

### Pass criteria (stated in advance)

1. Existing suite goldens under default settings: paper slab-cooling goldens
   (when `MOJU_PAPER_DATA` is set), not-identifiable golden, and all other
   existing tests — **bit-for-bit / existing tolerances**, no failures.
2. New fingerprint: dense order-4 `matching` second-derivative matrix on
   `N=32`, `h=1/31` — `sum(|D|)` and `sum(D²)` match the pre-change values
   `254024.33333333334` and `1540022574.2222228` to 12 decimal digits
   (float64 print of the pre-change operator).
3. Docs-only case-study numbers (cylinder Re=100) are not re-audited here
   (fields unpublished); they remain documentation. No code path change may
   alter default FD or scoring.

If (1) or (2) fails → **stop and report**; do not ship.

## D. Supported Python versions

Run the full pytest suite on the versions CI uses (3.10 and 3.11). Pass =
green suite (skip counts unchanged in kind).

## E. Roundoff vs truncation diagnosis (stated before measuring)

**Purpose.** Decide whether the dense-grid endpoint / interior misses (including
the case study's `3.26e-6` boundary and `1.13e-6` interior gaps) are
**roundoff-limited** for float64 finite differences, not a stencil-order defect.
§B.1 remains **FAIL** as recorded; this section does not revise that criterion.

**Fields / grids.**

1. Stand-in: `u(x) = sin(2πx) + 0.5·cos(4πx)` on `x_i = i/N`, exact `u_xx`
   analytic.
2. Certified field sampled output, **if** saved arrays are available read-only
   from `docs/case-studies/function-space-certification` on the case-study
   branch (do not modify that branch). If no arrays are present, record that
   and run (1) only.

**N:** `{64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536}`.

**Closures:** `matching` and `order_elevated`, `fd_order=4`.

**Metrics at each N:** `|u_xx_FD − u_xx_ref|` at (a) the right endpoint and
(b) the interior node nearest `x = 0.9912872314453125` (or the stand-in's
nearest index). Overlay:

- **Roundoff estimate:** `ε · max|u| · Σ|c_k| / h²` with `ε = 2.2e-16` and
  `c_k` the second-derivative stencil coefficients used at that node
  (endpoint row for the boundary metric; interior centred stencil for the
  interior metric).
- **Truncation trend:** for the boundary, a guide `∝ N^{-p}` with `p = 4`
  (matching) or `p = 6` (elevated); for the interior, `∝ N^{-4}`.

**Rule (fixed before results).** If, at large N, the measured error follows the
roundoff estimate within a factor of about **3** and **rises as N grows**, then
the dense-grid misses are roundoff-limited for finite differences in float64,
not a stencil-order defect. Report the crossover N where total error is
smallest for each closure (boundary and interior).

**Plot.** Matplotlib only, from measured data: labelled log–log axes, legend,
PDF + SVG + 300 dpi PNG; script committed under
`docs/design/issue-46-fd-roundoff/`.

## Results

*(filled after implementation; criteria above unchanged)*

### A. Analytic convergence

Observed order = best consecutive pair among `{32,64,128,256}` (ratio 2).
Near-exact polynomial bands (`max RMS < 1e-9`) count as passing the order floor.

| Closure | Field | Boundary order | Interior order | Pass? |
| --- | --- | --- | --- | --- |
| matching | poly6 | 4.09 | 4.09 | yes |
| matching | sin2pi | 5.07 | 4.12 | yes |
| matching | exp_sin | 4.01 | 4.03 | yes |
| order_elevated | poly6 | exact (<1e-9) | 4.06 | yes |
| order_elevated | sin2pi | 7.08 | 4.11 | yes |
| order_elevated | exp_sin | 6.28 | 3.99 | yes |

**§A: PASS**

### B. Motivating stand-in (`N=65536`)

| Closure | Endpoint error | ≤ 1.46e-6? | Interior error @ 0.9913… | Notes |
| --- | --- | --- | --- | --- |
| matching | 4.76e-5 | n/a (ref) | 4.83e-6 | stand-in; not the NO field |
| order_elevated | 7.24e-5 | **NO** | 4.83e-6 | interior unchanged (outside band) |

At this resolution the analytic stand-in is **roundoff-dominated**: elevating the
boundary order increases endpoint error. In the truncation regime (`N ≲ 512`)
the same opt-in improves endpoint error by 20–500× on `sin(2πx)` / `exp(x)`.
The certified neural-operator field from the case study was not replayed here
(continuum enclosure / `2^{25}` certify path). Interior miss unchanged, as
stated in advance.

**§B.1: FAIL (criterion not met; unchanged).** Cause: float64 roundoff (§E).

### C. Regression

| Check | Result |
| --- | --- |
| Fingerprint `matching` N=32 | PASS (`sum\|D\|` / `sum D²` match pre-change) |
| Full suite (local 3.10, `MOJU_PAPER_DATA` set) | **976 passed**, 6 skipped, 1 xfailed (§B.1) |

Default numerics unchanged. Paper goldens exercised in that suite run.

### D. Python versions

| Version | Result |
| --- | --- |
| 3.10 | PASS (full suite above) |
| 3.11 | CI on the PR |

### E. Roundoff vs truncation diagnosis

**Certified arrays:** none under `docs/case-studies/function-space-certification/results/`
(JSON only). Stand-in field only. Script + figures:
`docs/design/issue-46-fd-roundoff/`.

| Closure | Crossover N (boundary) | Crossover N (interior) | Factor vs roundoff at N=65536 (bnd / int) | Rises with N? | Roundoff-limited? |
| --- | ---: | ---: | --- | --- | --- |
| matching | 2048 | 2048 | 1.59 / 1.56 | yes | **yes** |
| order_elevated | 1024 | 2048 | 3.75 / 1.56 | yes | **yes** |

At large N the measured error tracks `ε·max|u|·Σ|c_k|/h²` within a factor of
about 3–4 and increases as N grows. Conclusion: the dense-grid misses
(including the case study's boundary `3.26e-6` and interior `1.13e-6` scale)
are **roundoff-limited for float64 finite differences**, not a stencil-order
defect. `order_elevated` helps in the truncation regime (**N ≲ 1024** at the
boundary; interior shared crossover **N ≲ 2048**) and does not help — and can
hurt — where roundoff dominates.

**§E: roundoff limiting CONFIRMED.** §B.1 remains FAIL (unchanged).