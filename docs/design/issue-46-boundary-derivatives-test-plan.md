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

## Results

*(filled after implementation; criteria above unchanged)*

### A. Analytic convergence

| Closure | Field | Boundary order | Interior order | Pass? |
| --- | --- | --- | --- | --- |
| | | | | |

### B. Motivating stand-in (`N=65536`)

| Closure | Endpoint error | ≤ 1.46e-6? | Interior error @ 0.9913… | Notes |
| --- | --- | --- | --- | --- |
| matching | | n/a | | |
| order_elevated | | | | |

### C. Regression

| Check | Result |
| --- | --- |
| Fingerprint `matching` N=32 | |
| Full suite / paper goldens | |

### D. Python versions

| Version | Result |
| --- | --- |
| 3.10 | |
| 3.11 | |
