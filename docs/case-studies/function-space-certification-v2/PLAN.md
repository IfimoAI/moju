# Case study v2: Moju 2.5.0 vs function-space certification

Cross-check of open-source Moju (PyPI `moju==2.5.0`) against an independent open-source certifier:

- Hsiang, George, Anandkumar, *Function-Space Certification for Neural Operators*, arXiv:2611.09038 (2026)
- Code: https://github.com/neuraloperator/function-space-certification-no

Moju is an architecture-agnostic sampled admissibility audit of outputs a surrogate actually produces. The paper gives formal worst-case bounds. Moju is a practical complement, never “certification.” No claims beyond the paper and this reproduction. No outreach to the authors.

This is a **new** study. The earlier Moju 2.4.2 run under `docs/case-studies/function-space-certification/` stays in the repository as an archived record and is linked only from this study’s report appendix. This plan does not build on that run’s results or conclusions.

Rules below are frozen **before** any comparison run. If a change is required later, record it as a deviation with the reason; do not retune after seeing results.

---

## Environment (recorded before comparison)

See `environment.md` and `pip-freeze.txt` in this folder.

| Item | Value |
| --- | --- |
| Moju | `2.5.0` from PyPI (import path is the venv `site-packages`, not the repository source) |
| Certifier checkout | commit `37e934e27391857f101d8ea3e202fd6576a08db9` |
| Poisson checkpoint | `models/poisson_1d/solution.pt`, SHA-256 `8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6` |
| Helmholtz checkpoint | `models/helmholtz_1d/solution.pt`, SHA-256 `8d5b1d63b6d6b72f90b9e3f967236093077799f2ac0fd86ba397a85358ea41b1` |
| Burgers checkpoint | `models/burgers_1d/solution.pt`, SHA-256 `9cae654da9f939836d5848dd4b898e161602fe4ed3bb67335d2d769d11061e58` |

Worktree: `moju-fsc-v2` on branch `case-study/function-space-certification-v2` from `main`. All study work stays in that worktree.

---

## Headline: Burgers governing viscosity (implied ν)

### Why Burgers

Moju 2.5.0’s built-in law-linked implied registry supports `burgers_equation` (kinematic viscosity ν as a **governing parameter** inferred pointwise from the field and compared with its declared value — a laminar Burgers coefficient, not turbulence or eddy viscosity; `implied_*` APIs unchanged). It does **not** support implied coefficients for `poisson_equation` or `helmholtz_equation` (both are listed as unsupported in the shipped registry). The study therefore tests Moju as shipped: no custom implied-parameter code outside Moju.

Registry entry (from `moju.monitor.law_implied_diagnostics._LAW_IMPLIED_ROWS`):

```text
"burgers_equation": [{
  "category": "constitutive",
  "name": "kinematic_viscosity_from_re",
  "output_key": "nu",
  "state_map": {"U": "U", "L": "L", "re": "re"},
  "implied_maker": implied_nu_burgers_equation,
  "residual_basename": "kinematic_viscosity_from_re/law_burgers_equation",
  "include_ref_delta": True,
}]
```

### How Moju computes implied ν (shipped behaviour)

`implied_nu_burgers_equation` recovers ν̃ from the Burgers balance:

1. `rhs = u_t + einsum(u_grad, u)` (inertial terms).
2. `β = _project_scalar_coefficient(rhs, u_laplacian)` — least-squares coefficient for `rhs ≈ β · u_laplacian` **over the last axis**.
3. For the released 1D Burgers model the last axis has length 1, so this projection is exactly the pointwise quotient `ν̃ = (u_t + u·u_x) / u_xx` (with `u_laplacian = u_xx`). Ill-conditioned divisions are NaN-masked by `_safe_ratio` (relative floor `1e-9` of max `|denominator|`, absolute floor `1e-30`).
4. A **global** LSQ coefficient on the identifiable mask is also stored as `nu_tilde_global` / `nu_star_global`. The scored field and the primary comparison quantity are the **per-point** values.

**Identifiability gate** (`_apply_viscosity_conditioning`), defaults:

| Gate | Default | Meaning |
| --- | --- | --- |
| `implied_term_fraction` | `0.1` | `‖ν ∇²u‖ / max_i ‖term_i‖ ≥ 0.1` |
| `implied_fit_quality_fraction` | `0.1` (same as term fraction if unset) | `‖ν ∇²u‖ / (‖ν ∇²u‖ + ‖rhs − ν ∇²u‖) ≥ 0.1` |
| `implied_min_identifiable_fraction` | `0.05` | row-level: enough selected points |
| `implied_min_identifiable_count` | `8` | absolute floor (scaled down on tiny grids) |

Points that fail the pointwise gates are NaN in the returned field (`identifiable_mask` / `not_identifiable_mask`). The row is **not identifiable** when too few points pass.

**Derivative fill (Path B / law FD recipes)** for `burgers_equation`:

| Law argument | Recipe |
| --- | --- |
| `u_t` | `dt` from `u` |
| `u_grad` | `jacobian` from `u` |
| `u_laplacian` | `vector_laplacian` from `u` |

Package defaults on `PathBGridConfig`: `diff_method="fd"`, `fd_order=4`, `fd_order_time=4`, `boundary_closure="matching"`, `periodic=False`. Temporal derivatives always use FD (never spectral). Spatial spectral differentiation is opt-in and requires `periodic=True`.

### Certifier Burgers model

Released checkpoint `models/burgers_1d/solution.pt` (SHA-256 above). Metadata:

- Declared / verified viscosity `ν = 0.01` (`data.viscosity`, `data.viscosity_verified`).
- Initial condition (forcing of the evolution): `u(x,0) = sin(2πx) + 0.5 cos(4πx)`.
- Domain: unit spatial period in `x`; training times `{j/16 : j = 0..16}` on physical horizon `[0, 1]`; residual script uses `FourierGrid((16384, 4096), lengths=(1.0, 17/16))` and `time_horizon=1.0`.
- Ansatz: `direct_fno`, tanh, `n_modes=[16,16]`, hidden 16, 2 layers.
- Paper residual script: `derivatives=2`, `Method("ibp", "gaussian", strategy="taylor_cell")`, `moment_order=16`.

Burgers residual requires derivative orders `(0,0), (1,0), (0,1), (2,0)` — i.e. pointwise/cell enclosures of `u`, `u_x`, `u_t`, `u_xx`. `DerivativeField.enclose(..., orders=...)` produces those enclosures. The study uses them for the certified ν interval; it does not invent a second implied-ν estimator outside Moju.

### Certified interval of implied ν

At each sample point, with interval arithmetic on the certified enclosures:

```text
ν_cert ∈ (u_t + u · u_x) / u_xx
```

Unbounded (certificate cannot bound ν) where the `u_xx` interval contains zero. This interval is **sound but conservative**: enclosures are combined without correlation. No finite width cutoff is applied; “unbounded” means only that the denominator interval contains zero.

Because Moju reports **per-point** ν̃ (1D last-axis LSQ), the comparison is **per point**. The global LSQ scalar is recorded for reference only and is not the primary containment check.

### Declared ν for Moju’s catalog model

Moju’s Burgers law uses `ν = U L / Re`. Constants are set so the catalog viscosity equals the checkpoint’s declared value: `U = 1`, `L = 1`, `re = 100` ⇒ `ν = 0.01`. No other reference scales.

### Moju settings (primary and secondary)

**Primary (what this study treats as the user path for this PDE):**

- `Laws.burgers_equation` with `law_implied_audits=True` (shipped implied-ν row).
- Path B fill with `fill_law_fd=True` and `PathBGridConfig`:
  - `diff_method="fd"`, `fd_order=4`, `fd_order_time=4`, `boundary_closure="matching"`
  - `layout="separable"`, `steady=False`, spatial field layout with **leading time axis** `(nt, nx, …)` as required by Moju’s unsteady Path B fill
  - `periodic=True` on the single spatial axis — declared because the released Burgers problem is periodic in `x`. Time is the leading axis and uses temporal FD (not a spatial `periodic` flag). Bare `periodic=False` would mis-state the spatial domain; that declaration is recorded here before any run.
  - `weighted_norms=False` on `compute_residuals` for these structured grids (default weight broadcast is incompatible with `(nt, nx)` Burgers residuals in 2.5.0; recorded before the run).
- `jax_enable_x64` for float64 FD.
- Grids: usual training-like resolution and moderate grids with **at most 1 024 points per dimension** (space and time). Finite-difference second derivatives become float64 roundoff-limited above about `N ≈ 1 024–2 048` (Moju issue #46 diagnosis). Frozen Moju grids: `(nx, nt) ∈ {(16, 17), (64, 64), (256, 128), (1024, 256)}`. No denser Moju FD grid.

**Deviation (derivative-field resolution for implied ν):** pointwise certified enclosures of `u, u_x, u_t, u_xx` are taken from a `DerivativeField` certified with the authors’ released code at `FourierGrid((64, 32), lengths=(1.0, 17/16))`, `Method("ibp","gaussian",strategy="taylor_cell")`, `moment_order=16`. The paper’s Burgers residual script uses `(16384, 4096)`; that residual certificate is attempted separately under the four-hour CPU budget. Reason: on this CPU, `(64, 32)` already takes about six minutes; the paper residual grid is not feasible within the budget.

**Secondary (optional, reported separately):** same grids with `boundary_closure="order_elevated"`.

### Pre-registered rules (implied ν)

**(i) Containment.** At points Moju marks identifiable (`identifiable_mask`), Moju’s implied ν̃ must lie inside the certified interval, up to a pre-stated FD error allowance. Report the fraction contained and the worst excess outside the interval (after allowance).

**Allowance (stated and justified now).** Moju’s ν̃ uses order-4 FD for `u_t`, `u_x`, and `u_xx`. The certified interval uses continuum derivative enclosures. The allowance is the propagated truncation-plus-roundoff bound on `|ν̃_FD − ν̃_exact_mid|` at each grid, **not** a retuning knob after results:

- Leading truncation for central order-4 first derivative: `O(h^4)` with coefficient from the stencil’s next Taylor term; for central order-4 second derivative: leading term `−(h^4/90) u^{(6)}` on the interior (same stencil family as Moju’s uniform FD).
- Roundoff model: `(Σ |stencil weights|) · h^{−p} · 2^{−52} · ‖u‖_∞` with `p = 1` for first derivatives and `p = 2` for second, using Moju’s index-space weight sums for the active closure.
- Quotient propagation: with midpoints `(n, d) = (u_t + u u_x, u_xx)` and absolute errors `(e_n, e_d)` from the derivative bounds above, take `|Δν| ≤ (e_n |d| + e_d |n|) / max(|d| − e_d, ε)^2` when `|d| > e_d`, else treat the point as allowance-uncontrolled for containment (report separately; do not widen the certified interval).
- Numerical constants `‖u‖_∞`, `‖u_x‖_∞`, `‖u_t‖_∞`, `‖u_xx‖_∞`, `‖u^{(6)}‖_∞` (and any time-axis analogues needed for `u_t`) are measured **once** from continuum value-enclosure midpoints with spectral differentiation and amplitude cutoff `|rfft|/N ≤ 1e-12`, written into `results/allowances.json`, and committed **before** Moju implied-ν results are interpreted. That measurement is setup for the allowance, not a comparison result. Allowances are never changed after Moju’s implied-ν numbers are seen.

**(ii) Identifiability.** Compare Moju’s not-identifiable points with points where the certified interval is unbounded (denominator contains zero). Report agreement, **false-identifiable** points (Moju returns a finite ν̃ where the certificate cannot bound ν), and **over-cautious** points (Moju masks a point where the certificate still returns a finite interval). Because the certified interval is conservative, a merely wide finite interval is **not** treated as unidentifiable. Threshold: unbounded iff `0 ∈ u_xx` (interval); no width cutoff.

**(iii) Verdict.** Moju’s implied-ν verdict is the constitutive deviation of ν̃ from the declared `ν = 0.01` on identifiable points (shipped fractional residual against the catalog model). Report whether that verdict is consistent with what the certified intervals allow: for each identifiable point, whether the certified interval intersects a pre-stated tolerance band around `0.01`, and whether Moju’s scored deviation agrees with “interval compatible with 0.01” vs “interval excludes 0.01”. Tolerance band for “compatible with declared ν”: the certified interval intersects `[0.01 − δ, 0.01 + δ]` with `δ = 0.01` (relative 100% band around the declared viscosity, chosen a priori as a coarse physical band; not retuned). Moju’s tier/score on the implied row is reported as-is.

A miss under (i)–(iii) is reported as unfavourable and does not by itself stop the study, except that a systematic setup mismatch (e.g. wrong viscosity, wrong domain declaration) must be investigated and recorded as a deviation before continuing.

---

## Numerical foundation (secondary): residual cross-checks

Short section. Not the headline.

### Models and forcing

| Case | Checkpoint | Forcing / IC | Paper residual settings |
| --- | --- | --- | --- |
| 1D Poisson | `poisson_1d/solution.pt` | `a(x) = sin(2πx) + 0.5 cos(4πx)` | `resolution = 2**25`, `Method("ibp","gaussian")`, `moment_order=16`, `derivatives=2` |
| 1D Helmholtz | `helmholtz_1d/solution.pt` | same forcing | `resolution = 2**25`, `Method("ibp","gaussian")`, `moment_order=16`, `derivatives=2`, `κ = sqrt((8π)^2 − 0.02)` |
| 1D Burgers (residual only) | `burgers_1d/solution.pt` | IC above | as in `scripts/burgers_1d_residual.py` |

### Certificate anchor

Certificates are **recomputed fresh** with the authors’ released code at the paper quadrature and method. Always call them “certificates computed with the authors’ released code.” Published table values are rounded to four significant figures and **cannot** anchor interval checks at this precision.

### Residual rules

1. **Exact-derivative reference** (spectral differentiation of continuum value-enclosure midpoints, amplitude cutoff `1e-12`) on Moju’s grids: its `L^∞` residual must lie inside the certified residual `L^∞` interval, and its `L^2` residual must be ≤ the certified `L^2` upper bound. No slack. If this fails, stop and investigate as a setup mismatch before any Moju residual scoring.
2. **Moju residual** under primary FD settings: report distance of Moju’s `L^∞` / `L^2` to the certified bounds, against a pre-stated FD truncation-plus-roundoff allowance (same stencil family; constants frozen before Moju residual interpretation, grids ≤ 1 024 per axis).
3. Optional secondary: `boundary_closure="order_elevated"`.

Poisson and Helmholtz are the residual foundation cases. Burgers residual certificate is recorded when feasible on this machine; if wall-clock on CPU exceeds a pre-stated budget of **four hours** for the paper Burgers residual script, record a deviation, keep the derivative-field certificates needed for implied ν, and do not claim a Burgers residual table match.

---

## Resolution consistency

On the Burgers implied-ν headline and on Poisson residual: Moju’s overall admissibility tier at the planned grids. **Stable** iff `overall_admissibility_level` is identical across those grids. A change does not stop the study; it is reported.

---

## Optional robustness tube

Only if the residual interval check (exact reference inside the certificate) passes for Poisson:

- ReLU robustness checkpoint `models/poisson_1d/robustness.pt` if used; otherwise skip and record.
- Function-space IBP tube at the paper ε; CROWN is not required on this machine if memory/time exceed local resources — record as deviation if skipped.
- Sample count, seed, and adversarial budget are fixed in the run script **before** the tube loop and echoed into `results/` JSON. Every checked continuum midpoint must lie within the certified output bounds; any violation stops the tube section.

---

## Figures and report

Publication figures with matplotlib only; real results only:

1. Implied ν vs space and time: Moju ν̃, certified bands, identifiability masks.
2. Residual foundation figure(s) for Poisson (and Helmholtz if run).

`REPORT.md`: one-paragraph summary; methods; tables under each rule including unfavourable findings; limits; appendix link to the archived Moju 2.4.2 case study folder. No result or rule changes after the fact.

---

## Deliverables and process

1. Commit this `PLAN.md` (and environment records) **before** any comparison or certificate interpretation used as a study result.
2. Freeze derivative-norm constants for allowances; commit.
3. Run certificates and Moju audits; write results JSON under `results/`.
4. Figures under `figures/`; `REPORT.md`.
5. Open a PR from `case-study/function-space-certification-v2`. Do not merge.

Standing constraints: no cloud spending; no attribution lines in commits, PRs, or docs; no contacting authors; no publishing.
