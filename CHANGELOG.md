# Changelog

All notable changes to moju are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [2.10.3] - 2026-12-16

### Changed

- Documentation: clarified that constitutive audits are the pointwise inference
  of governing parameters or closure terms; scoped the laminar vs
  turbulence-closure distinction.

### Notes

- Docs and public docstrings only. No API, behaviour, figure, or case-study
  result changes.

## [2.10.2] - 2026-12-16

### Changed

- Documentation: clarified that implied parameters are governing parameters
  inferred pointwise from the field and compared with their declared values,
  not a turbulence or eddy viscosity.

### Notes

- Docs and public docstrings only. No API or audit behaviour changes.
- Release checks:
  [`docs/design/2.10.2-release-checks.md`](docs/design/2.10.2-release-checks.md).

## [2.10.1] - 2026-12-13

### Added

- Trusted Publishing workflow for PyPI/TestPyPI (OIDC; no API-token secret in
  the automated path) and [`docs/release-process.md`](docs/release-process.md).
- README table covering every optional install extra, with a drift test that
  fails if `pyproject.toml` extras are missing from the table.
- Homepage and Documentation project URLs (`https://ifimolab.com/moju`);
  Python classifiers aligned with the CI matrix (3.10–3.13); inventory of
  experimental APIs in [`docs/experimental-features.md`](docs/experimental-features.md).
- Contributor Covenant 2.1 (`CODE_OF_CONDUCT.md`), GitHub issue templates, and a
  short “how to add a governing law” section in `CONTRIBUTING.md`.
- [`docs/related-tools.md`](docs/related-tools.md) note on PDECheck and how Moju
  differs (factual; no performance claims).

### Notes

- Documentation, release infrastructure, and community files only. Audit
  behaviour is unchanged from 2.10.0.
- Phase-3 regression:
  [`docs/design/2.10.1-phase3-regression.md`](docs/design/2.10.1-phase3-regression.md).

## [2.10.0] - 2026-12-11

### Added

- Batched `evaluate` attaches side specs (Boundary / IC / Conservation / Frame /
  ForceField / Oscillator / InterfaceEnergy) or raises; never silent omit.
  Amendment **1-R**; seeds **11201–11260**; stacked \(\tau\) for FF2.
  ([`docs/design/2.9.1-item1-results.md`](docs/design/2.9.1-item1-results.md);
  tutorial [`docs/tutorials/batched-evaluate-side-specs.md`](docs/tutorials/batched-evaluate-side-specs.md)).
- Opt-in **weakly-viscous** `implied_min_term_ratio` guard (default off).
  Amendment **2-R**; seeds **11301–11420**; WV \(\beta\in\{1,2,5,10\}\).
  ([`docs/design/2.9.1-item2-results.md`](docs/design/2.9.1-item2-results.md);
  tutorial [`docs/tutorials/weakly-viscous-guard.md`](docs/tutorials/weakly-viscous-guard.md)).
- Opt-in `OscillatorSpec.method="projection"` (default remains `"ls"`).
  Provenance re-run on committed `8c3fb6a`; seeds **5901–5960**; \(N=3072\).
  ([`docs/design/2.9.1-item3-results.md`](docs/design/2.9.1-item3-results.md)).
- Schema **2.2** results layers, profiles, and report card (additive; core
  default parity). Provenance re-run on committed feature; packs A/B.
  ([`docs/design/2.10.0-item4-results.md`](docs/design/2.10.0-item4-results.md);
  tutorial [`docs/tutorials/results-report-card.md`](docs/tutorials/results-report-card.md)).
- Opt-in **`InterfaceEnergySpec`**: default `scale="structural"`; physical
  \(F_{\mathrm{fluid}}\) required (no artificial added mass). Amendment **7-S**;
  seeds **9001–9900** / **10001–10900**.
  ([`docs/design/2.10.0-item7-results.md`](docs/design/2.10.0-item7-results.md);
  tutorial [`docs/tutorials/interface-energy.md`](docs/tutorials/interface-energy.md)).

### Dropped (evaluated, not shipped)

- **`StatisticalConvergenceSpec`** under amendment **5-R** (STAT0 Settled fails
  honest zero-mean fixtures):
  [`docs/design/2.10.0-item5-results.md`](docs/design/2.10.0-item5-results.md).
- **`gci()` Celik 2008** under amendment **6-R** (half-digit \(e_{\mathrm{ext}}\)
  miss on \(p<1\) column; NPARC independent check passed):
  [`docs/design/2.10.0-item6-results.md`](docs/design/2.10.0-item6-results.md).

### Fixed

- Declared \(\nu_\star\) resolution under batched `evaluate` is tracer-safe and
  restores pre-integration precedence: \(\nu\), then \(\mu/(\rho U L)\) if
  \(\rho U L\neq 0\), then \(1/\mathrm{Re}\) if \(\mathrm{Re}\neq 0\), else
  \(1.0\) (nested `jnp.where`; no short-circuit to \(1.0\) when \(\rho U L=0\)).

### Notes

- Provenance retrospective for 2.8.0 / 2.9.0 gated decisions:
  [`docs/validation/provenance-2.8-2.9.md`](docs/validation/provenance-2.8-2.9.md).
- Defaults unchanged when new opt-in specs / constants are unused.
- No separate 2.9.1 release; Items 1–3 ship in 2.10.0.
- Phase-3 regression:
  [`docs/design/2.10.0-phase3-regression.md`](docs/design/2.10.0-phase3-regression.md).

## [2.9.0] - 2026-12-10

### Added

- Opt-in **force–field consistency** (`ForceFieldSpec`, Strakeline S2 / #96):
  exact-circle fluid-side ∮(−pI+τ)·n with interior NaN blanking; gate
  \(E_{\mathrm{interp}}\) from single-grid bicubic vs fluid-quad (\(C_{\mathrm{sg}}=1\)).
  Dual-set SHIP: [`docs/design/2.9.0-item1-results.md`](docs/design/2.9.0-item1-results.md).

### Dropped (evaluated, not shipped)

- **S3 realism** (harmonics / AM / transients / switching): S3A/S3B fail
  ([`docs/design/2.9.0-item2-results.md`](docs/design/2.9.0-item2-results.md)).
- **Multi-body piggyback mask helpers:** noisy FAR on main cylinder mask
  0.033–0.040 ([`docs/design/2.9.0-item3-results.md`](docs/design/2.9.0-item3-results.md)).

### Corrections to 2.8.0 documentation

- Masked **curved-wall** no-slip was not gated on noisy data in 2.8.0 BC/IC
  (domain faces only); 2.9.0 cylinder-mask noisy FAR = 0.033–0.040
  ([#103](https://github.com/IfimoAI/moju/issues/103)).
- **`calibrated_patch` marked experimental**: every-cell 1D re-score of saved
  `#74` cells fails under amendment E
  ([`docs/design/2.8.0-item1-rescore.md`](docs/design/2.8.0-item1-rescore.md)).
  API retained; default remains `"legacy"`.

### Notes

- **OscillatorSpec**: use on clean, steady, single-mode signals only after S3
  realism DROP (Fourier-projection follow-up
  [#104](https://github.com/IfimoAI/moju/issues/104)).
- Defaults unchanged when new opt-in specs are unused.
- Tutorial: [`docs/tutorials/strakeline-cylinder-pack.md`](docs/tutorials/strakeline-cylinder-pack.md).

## [2.8.0] - 2026-12-10

### Added

- Opt-in **boundary / initial-condition audit** (`BoundarySpec`,
  `InitialConditionSpec`): noise-aware floors for all kinds (worst-point + EV
  correction). Defaults unchanged when specs are omitted.
  ([`docs/design/2.8.0-item2-results.md`](docs/design/2.8.0-item2-results.md);
  tutorial [`docs/tutorials/boundary-ic-audit.md`](docs/tutorials/boundary-ic-audit.md)).
- Opt-in **integral conservation budgets** v3 (`ConservationSpec`): dual mean∨RMS
  checks with Šidák noise-only threshold
  \(T \ge 3 E_{\mathrm{sys}} + \kappa_s E_{\mathrm{noise}}\) (κ_s = 3.321).
  Defaults unchanged when specs are omitted.
  ([`docs/design/2.8.0-item3-v3-results.md`](docs/design/2.8.0-item3-v3-results.md);
  tutorial [`docs/tutorials/conservation-budgets.md`](docs/tutorials/conservation-budgets.md)).
- Opt-in **calibrated patch implied-identifiability** (`implied_identifiability="calibrated_patch"`)
  with EIV / conformal scale `s` (#74). Default remains `"legacy"`.
  **Experimental as of 2.9.0 record correction** (every-cell 1D re-score fails).
  ([`docs/design/2.8.0-item1-results.md`](docs/design/2.8.0-item1-results.md);
  tutorial [`docs/tutorials/calibrated-patch-verdicts.md`](docs/tutorials/calibrated-patch-verdicts.md)).
- Opt-in **frame acceleration** (`FrameAccelerationSpec`) for body-frame momentum
  budgets and law residuals (Strakeline S1). Defaults unchanged when omitted.
  ([`docs/design/2.8.0-item-s1-results.md`](docs/design/2.8.0-item-s1-results.md)).
- Opt-in **oscillator implied \(C_m\), \(C_v\)** (`OscillatorSpec`) (Strakeline S3).
  Defaults unchanged when omitted.
  ([`docs/design/2.8.0-item-s3-results.md`](docs/design/2.8.0-item-s3-results.md)).
- Opt-in **reference-relation registry** (Strakeline S4): versioned cylinder St–Re
  and Cd–Re bands (`moju.monitor.reference_registry`).
  ([`docs/design/2.8.0-item-s4-results.md`](docs/design/2.8.0-item-s4-results.md)).
- Tutorial: [`docs/tutorials/strakeline-cylinder-pack.md`](docs/tutorials/strakeline-cylinder-pack.md).

### Notes / known limitations

- **Force–field consistency (Strakeline S2)** was evaluated and **not shipped**
  (corrective field-integration attempt failed S2A). Results:
  [`docs/design/2.8.0-item-s2-corrective-results.md`](docs/design/2.8.0-item-s2-corrective-results.md).
  Archive: `archive/2.8.0-s2-force-field`. Follow-up: issue
  [#96](https://github.com/IfimoAI/moju/issues/96).
- **Conservation history:** v1 DROP
  ([`docs/design/2.8.0-item3-results.md`](docs/design/2.8.0-item3-results.md);
  archive `archive/2.8.0-item3-conservation-v1`); v2 confirmation DROP
  ([`docs/design/2.8.0-item3-v2-results.md`](docs/design/2.8.0-item3-v2-results.md) /
  [#87](https://github.com/IfimoAI/moju/pull/87)); **v3 shipped**
  ([`docs/design/2.8.0-item3-v3-results.md`](docs/design/2.8.0-item3-v3-results.md)).
- S1 noisy law residual reaches detection ≥0.95 at **5×** (not 3×) for all
  registered σ/colour bands; S3 fixtures are synthetic oscillators only.
- Masked curved-wall no-slip **not** gated on noisy twins in #75 (faces only);
  see 2.9.0 Item 3 FAR 0.033–0.040 and [#103](https://github.com/IfimoAI/moju/issues/103).
- **Defaults remain unchanged** when the new opt-in specs / flags are unused
  (2.7.0 product behaviour).

## [2.7.0] - 2026-12-09

### Added

- Report schema **2.1** (additive optional fields for violations / verdicts / `Y`
  / conformal metadata when present).
- CLI: `moju audit <config> --json` (no new core dependencies).
- Optional `moju[mcp]` read-only MCP server (`mcp>=1.0,<2`): explicit file paths
  only; `import moju` does not import the MCP SDK.
- Tutorial: `docs/tutorials/agent-interface.md`.

### Notes / known limitations

- BC/IC audit, integral conservation budgets, and calibrated patch verdicts were
  **evaluated and not shipped** in 2.7.0 (go/no-go DROP). Results:
  [`docs/design/2.7.0-item1-results.md`](docs/design/2.7.0-item1-results.md),
  [`docs/design/2.7.0-item2-results.md`](docs/design/2.7.0-item2-results.md),
  [`docs/design/2.7.0-item3-results.md`](docs/design/2.7.0-item3-results.md).
  Registration log: [`docs/design/2.7.0-registration-log.md`](docs/design/2.7.0-registration-log.md).
  Archives: `archive/2.7.0-item1-calibrated`, `archive/2.7.0-item2-bcic`,
  `archive/2.7.0-item3-conservation`. Fresh seeds required for any 2.8 retry
  (issues #74–#76).
- Defaults remain 2.6.0 when the new agent surface is unused.

## [2.6.0] - 2026-12-09

### Added

- Opt-in per-point implied-parameter error estimates `Y` (`implied_error_estimates=True`,
  default **False**): Richardson `h/2h/4h` truncation probe + dtype roundoff, with
  `error_half_width`, `truncation_reliable`, and provenance on implied results (PR A).
- Opt-in implied verdicts vs a declared parameter and coarse-grid warning
  (`ρ=0.5`, `f=0.25`) when estimates are enabled (PR C).
- Optional adapters / loaders behind extras: `moju[torch]`, `moju[neuraloperator]`,
  `moju[physicsnemo]`, `moju[datasets]` (PR E).
- Optional training callback `moju.train.MojuAuditCallback` behind `moju[train]` (PR F).
- Audit report schema **2.0**, HTML writer, and model-card Markdown behind
  `moju[report]` (PR G).
- Tutorials under `docs/tutorials/` for estimates, verdicts, legacy gate tuning,
  adapters, callback, and HTML reports.

### Notes / known limitations

- **`Y` is a diagnostic, not a gate.** Default audits keep the legacy term-fraction
  identifiability path; published 2.5.0 behaviour is unchanged when estimates are off.
- On realistic / case-study Burgers fields under the shipped PR A reliability rule,
  only about **0.3%** of points are `truncation_reliable` on `64×64` and about **5%**
  on finer stored subsamples — always read the reliability mask.
- The error-based identifiability gate (plan PR B / §2) was **dropped** after §1b
  evaluation (`DROP_PR_B`); see `docs/design/2.6.0-pr-a2-results.md`. Redesign tracked
  in 2.7.0 (issue #59), together with the resolution-consistency audit (plan item D).
- Residual multi-resolution tooling still has **no residual error bars** in 2.6.0.
- Case-study JSON on `main` remains documented validation only (not CI-gated).
- FD roundoff ceilings from 2.5.0 still apply on very fine float64 grids.

## [2.5.0] - 2026-12-05

### Added

- Opt-in Path B ``boundary_closure="order_elevated"``: Fornberg one-sided
  boundary rows at one formal order above the interior (``2→4``, ``4→6``,
  ``6→8``), with interior stencils unchanged. Default remains ``"matching"``
  (no change to published scores or goldens).
- Sparse application of matching / reduced / elevated / periodic 1D FD
  stencils (no dense ``n×n`` matrix), so large grids stay practical.

### Notes

- ``order_elevated`` is an improvement for **coarse and moderate** grids in the
  truncation regime (roughly ``N ≲ 1024`` at the boundary for the issue #46
  stand-in; interior crossover near ``N ≈ 2048``). On very fine grids, float64
  roundoff (``∝ Σ|c_k|/h²``) dominates: elevating the boundary order does not
  help and can hurt. §E diagnosis (stand-in, ``N = 65,536``): measured error
  factors vs the roundoff estimate are **1.59 / 1.56** (matching,
  boundary / interior) and **3.75 / 1.56** (``order_elevated``, boundary /
  interior). The elevated boundary factor exceeds the rule's ``about 3``;
  the roundoff-limited conclusion rests on the **default** ``matching``
  closure (factors well within about 3, errors rising with ``N``). Dense-grid
  pointwise FD misses (including the function-space case study's recorded
  gaps) are therefore treated as roundoff-limited for float64 FD, not a
  stencil-order defect; see ``docs/design/issue-46-fd-roundoff/`` and
  issue #46.
- High-accuracy audits on dense non-periodic grids should use solver/autodiff
  derivatives or a future spectral / Chebyshev Path B mode.
- Path A / Path B notebooks pin the paper-training stack (Python 3.11.14,
  ``jax``/``jaxlib`` 0.9.1, ``optax`` 0.2.7, ``numpy`` 2.4.3) and seed Path A
  RNGs so the published constitutive score (93.42%) reproduces within the
  existing 0.5 pp tolerance; see issue #49 and ``docs/paper_metadata.md``.

## [2.4.2] - 2026-10-29

### Fixed

- Corrects the 2.4.1 classification rule: a point is **non-finite** only when a
  required input or residual component is non-finite. Failed or undefined
  conditioning with finite inputs (for example a 0/0 ratio) is **not
  identifiable**, not non-finite. Quiet regions with vanishing viscous and
  inertial terms no longer inflate ``n_nonfinite`` or force strict
  **Incomplete**. Default ``"flag"`` scores and tiers are unchanged.

## [2.4.1] - 2026-10-29

### Fixed

- Implied-audit evaluation coverage no longer treats not-identifiable points as
  ``n_nonfinite`` under ``nonfinite_policy="strict"``. Coverage records gain
  ``n_not_identifiable``; ``n_selected = n_total − n_masked − n_not_identifiable``.
  Partially identifiable implied audits with finite selected samples stay scored
  (not Incomplete). Fully not-identifiable rows remain **Not identifiable**.
  Default ``"flag"`` scores and tiers are unchanged.
- Non-finite inputs (or non-finite conditioning) at a point count as
  ``n_nonfinite``, never as not identifiable. A point is not identifiable only
  when the scoring-path conditioning test is finite and fails thresholds; a
  genuine non-finite at a selected point still yields Incomplete under strict.
  Superseded in part by 2.4.2 (undefined conditioning from finite inputs is not
  identifiable, not non-finite).

## [2.4.0] - 2026-10-29

### Added

- **Evaluation coverage on every verdict.** Each scored law / implied audit (and
  the aggregate) reports ``n_total``, ``n_masked``, ``n_selected``, ``n_finite``,
  ``n_nonfinite``, and ``coverage_status`` (``ok`` / ``incomplete`` / ``empty``).
  Non-finite residual samples remain tolerated by NaN-aware reductions, but the
  verdict now states what it was computed on. Optional ``eval_mask_label`` records
  provenance for explicit exclusions (masked points never count as non-finite).
- **``nonfinite_policy``** on ``audit`` / ``evaluate``: ``"ignore"``, ``"flag"``
  (default; scores and tiers unchanged — backward compatible), ``"strict"``
  (any non-``ok`` coverage → ``score = null``, tier ``Incomplete``, meaning not
  assessable — distinct from ``Not identifiable``). Under ``"flag"``, an empty
  evaluation still scores ``0`` with ``coverage_status = "empty"`` (no evidence,
  not evidence of failure). Batched and loop evaluate paths share the same
  coverage records.

### Fixed

- Preserve each step's recorded non-finite policy in audit-scope monitor-log
  exports, including per-key verdicts, series, coverage metadata and enriched
  log scores. Invalidate cached exports when the recorded policy changes.
- Keep evaluation-coverage counts in residual-element units when applying a
  spatial mask to vector/tensor residuals. Selected non-finite components remain
  visible and make strict evaluation Incomplete; explicitly excluded components
  do not. Masks ignored by the residual masker do not create fictitious exclusions.

### Known limitations

- Coverage counts non-finites in the **residual** array only; a non-finite
  required input whose residual stays finite is still reported as
  ``coverage_status = "ok"`` (input-sample mapping planned for a follow-up).

Reported and patched by Massimiliano Brighindi.

## [2.3.2] - 2026-10-18

### Changed

- Packaging metadata and README update only (package description, keywords,
  README introduction). No code or behaviour changes.

## [2.3.1] - 2026-10-16

### Fixed

- **Batched ``evaluate`` treated a Not-identifiable implied law as a category
  failure (since 2.1.0).** When an implied-parameter fit was ``Not
  identifiable`` (e.g. inertia-dominated flow where the viscous term is
  negligible), the jit/vmap path NaN-gated the residual but omitted
  ``implied_identifiability`` on the host entry. ``audit`` then scored the
  constitutive category as ``0.0`` and the overall tier became
  ``Non-Admissible`` / ``Unknown``. The audit and ``evaluate_debug_loop``
  paths were already correct (overall tier followed the remaining laws).
  Users of batched ``evaluate`` with inertia-dominated data should re-run.
  Paper figures are unaffected (they use the audit / paper-golden path).
  Also: Not-identifiable and Insufficient-points scores are ``null`` in
  reports and JSON exports (never ``NaN`` or ``0.0``); serializers accept
  ``json.dumps(..., allow_nan=False)``.
- Golden fixture ``tests/goldens/not_identifiable/tg_re100.json`` plus path
  coverage (audit, loop, batched, regions, mixed batch, loop↔batch equality,
  strict JSON export).

## [2.3.0] - 2026-10-16

### Added

- **Region-aware implied-law fitting and per-region scoring.** Optional
  ``regions`` (``dict[str, mask]`` or integer labels + ``region_names``) on
  ``ResidualEngine`` / ``TorchResidualEngine``, ``compute_residuals``, and
  ``evaluate``. Precedence: per-call > constructor (not via ``constants``).
  With ``regions=None``, behaviour is bit-identical to 2.2.0.
  - Derivatives always use the full field; regions only select points for LSQ
    fits and score reductions (0/1 weights; jit/vmap-safe).
  - Per region: ``n_points``, ν̃/μ̃ (viscosity implied rows), fit quality,
    identifiability / insufficient-points status, per-law score and tier,
    worst-point index. Global scores are unchanged and are not aggregated from
    regions.
  - Default ``region_min_points=16`` is a **fit floor** only (not a percentile
    adequacy threshold; documented; not dataset-tuned).
  - When ``implied_metric="percentile"``, report ``percentile_status`` /
    ``percentile_tail_count`` per region and globally
    (``n × (1 − p/100)``; ``equivalent_to_worst_point`` / ``low_tail_count`` /
    ``ok``).
  - ``audit(..., regions=/region_names=/region_min_points=)`` supported
    (per-call > constructor; needs ``last_residual_dict`` when setting regions).
  - ``evaluate(..., regions=...)`` uses the batched ``jax.jit`` / ``jax.vmap``
    path (static 0/1 weight stacks); status strings derived on the host. No
    silent loop fallback when regions are set (``evaluate_debug_loop=True`` only).
  - ``evaluate`` with opt-in ``implied_metric="percentile"`` /
    ``implied_noise_normalization`` (no regions) is also batched. Path B /
    ``fill_law_fd`` remains loop-only; regions + Path B raise unless debug loop.
  - Provenance: region names, point counts, mask SHA-256, ``region_min_points``,
    plus existing ``implied_scoring_settings`` and Moju version.
  - Docs: [`docs/MIGRATION_2.2_to_2.3.md`](docs/MIGRATION_2.2_to_2.3.md),
    region section in [`docs/law_implied_audits.md`](docs/law_implied_audits.md).

## [2.2.0] - 2026-10-13

### Added

- **Opt-in robust scoring for law-linked ``implied_delta`` rows.** Defaults are
  unchanged from 2.1 (``implied_metric="worst_point"``,
  ``implied_noise_normalization=False``), so published slab-cooling paper
  results reproduce exactly under default settings. Governing-law scoring is
  unaffected.
  - ``implied_metric="percentile"`` with ``implied_percentile`` (default **95**)
    aggregates ``|δ|`` (or noise-normalized ``|δ_nn|``) by percentile instead of
    ``max``.
  - ``implied_noise_normalization=True`` scores
    ``δ_nn = (F − implied) / (|F| + ε + ε_norm)`` where
    ``ε = |r_balance| / (|basis| + ε_m)`` is the property-unit noise level from
    the catalog/model balance residual (ratio recovery: ``ε = |F − implied|``;
    LSQ viscosity: ``ε`` from ``|rhs − β_F · ∇²u| / |∇²u|``, scaled to μ when
    needed). Use for noisy or derivative-limited data and second-derivative-based
    implied properties; combine with either metric.
  - **Per-call configuration:** ``implied_metric``, ``implied_percentile``, and
    ``implied_noise_normalization`` are accepted on ``ResidualEngine`` /
    ``TorchResidualEngine`` constructors, ``compute_residuals``, ``audit``, and
    ``evaluate``. Precedence: **per-call kwarg > constructor kwarg >
    ``constants`` > module default**. Any conflict between sources raises a
    ``UserWarning`` naming both sources and the value used. The ``constants``
    route remains supported (no deprecation in 2.2). Invalid values raise clear
    errors. ``MonitorConfig`` does not yet expose these fields (follow-up).
  - **Scoring provenance:** every ``audit`` / ``evaluate`` report (and JSON
    export summary) records ``implied_scoring_settings``
    (``implied_metric``, ``implied_percentile``, ``implied_noise_normalization``,
    ``moju_version``). Scores and tiers from default vs opt-in settings are not
    directly comparable.
  - Reports (Python ``audit()``, JSON export, PDF, Plotly worst-keys) record the
    metric / normalization used for every implied row and always show the raw
    worst-point ``max |δ|`` alongside (``r_max_raw``).
  - Paper goldens for all seven slab-cooling architectures under
    ``tests/goldens/paper_slab_cooling/`` (SHA-256 + expected scores/tiers);
    opt-in via ``MOJU_PAPER_DATA`` (bundles never committed). Docs: reproducing
    paper figures (93.19% fields vs 93.42% training-log) and when to prefer
    noise normalization.

## [2.1.0] - 2026-10-13

### Fixed

- **Law-linked implied viscosity (NS / Stokes / Burgers).** Previously the
  Navier–Stokes and Stokes implied-μ paths recovered
  ``μ̃ = β · ρ · |u|_local · L`` from a Reynolds-style group that used **local
  speed**. Viscosity is a material property; that construction biased ``μ̃``
  wherever local speed differed from the reference (walls, stagnation), even
  when the momentum residual was at machine precision on exact analytic flows
  (Kovasznay, Taylor–Green). **2.1** recovers
  ``ν̃* = argmin ||(u_t + (u·∇)u + ∇p − f) − ν* ∇²u||`` by last-axis LSQ
  (plus a domain projection on the identifiable set), then
  ``μ̃ = ρ U L ν̃*`` with **declared** reference ``U`` and ``L``. Implied
  Reynolds numbers use the same reference scales, never local speed.
  ``Models.dynamic_viscosity_from_re`` uses ``(rho, U, L, re)``. Burgers
  already returned ν̃ from LSQ; it gains the same conditioning gate and
  ``Rẽ = U L / ν̃`` reporting. On Kovasznay flow (Re = 40, default gate),
  implied ν recovers the exact value within ~1e-14 relative (machine
  precision) on kept points with exact derivatives (kept fraction 100% at
  n = 16 and n = 64); with Path B FD4 fill, mean relative error on kept
  points decreases with resolution (~10% at n = 32 → ~1% at n = 64).

- **Conditioning gate.** A point is kept only if **both** hold
  (``implied_term_fraction`` / ``implied_fit_quality_fraction``, defaults
  **0.1**):
  (1) **term fraction** ``|β ∇²u| / max_i |term_i|`` ≥ term threshold;
  (2) **fit quality** ``|β ∇²u| / (|β ∇²u| + |rhs − β ∇²u|)`` ≥ fit threshold.
  Excluded points are NaN-masked; ``excluded_fraction`` is logged. If too few
  points remain (``implied_min_identifiable_fraction`` /
  ``implied_min_identifiable_count``), the row is **Not identifiable**
  (listed with excluded fraction and reason in the Python report, JSON
  export, PDF, and Plotly dashboard; omitted from category/overall rollup
  so it does not zero admissibility — “Not identifiable” means the check
  could not be evaluated, not that it passed). Compact flags:
  ``entry["implied_identifiability"]``.

### Changed

- Scores/tiers for
  ``constitutive/dynamic_viscosity_from_re/law_momentum_navier_stokes/implied_delta``,
  ``constitutive/dynamic_viscosity_from_re/law_stokes_flow/implied_delta``, and
  (gate-related NaNs on)
  ``constitutive/kinematic_viscosity_from_re/law_burgers_equation/implied_delta``.
  See [`docs/MIGRATION_2.0_to_2.1.md`](docs/MIGRATION_2.0_to_2.1.md).
- High-Re Taylor–Green (viscous term ≪ inertia) may exclude most points under
  the default gate and report **Not identifiable**; lower-Re / viscous-dominant
  regions remain scored.

### Deprecated

- ``Models.dynamic_viscosity_from_re(..., u=...)`` — keyword alias for ``U``.
  Emits ``DeprecationWarning``; **removal planned in moju 3.0**. Prefer ``U=``.

### Known limitations

- Implied viscosity is identifiable only where the viscous term is a meaningful
  fraction of the local balance; inertia-dominated regions are excluded by
  design.
- Declared ``U`` and ``L`` must match the Reynolds definition used in the law;
  Moju does not infer them from the velocity field.
- Fourier / thermal-diffusivity implied rows are unchanged (paper slab-cooling
  path unaffected).

## [2.0.0] - 2026-10-11

Major release: Path B derivative defaults and residual scoring defaults change.
Admissibility **tier cutoffs** are unchanged. See
[`docs/MIGRATION_1x_to_2.0.md`](docs/MIGRATION_1x_to_2.0.md),
[`docs/phase_a_fd_impact_report.md`](docs/phase_a_fd_impact_report.md), and
[`docs/phase_a5_periodic_safeguard.md`](docs/phase_a5_periodic_safeguard.md).

### Breaking

- **`PathBGridConfig.fd_order` / `fd_order_time` default to `4`** (was `None` → `jnp.gradient`).
  Use `fd_order="legacy"` or `None` for 1.x bit-exact FD fill.
- **`weighted_norms=True` by default** on `ResidualEngine.compute_residuals`, with a
  **95th-percentile safeguard**: scoring uses
  `max(weighted_R_eff, p95(|r|))`. Pass `weighted_norms=False` for 1.x unweighted scoring.
- Scores/tiers on Path B FD audits can shift (typically lower residual on smooth fields;
  Kovasznay Path B often Moderate→High under fd4). Supplied-derivative audits are unchanged
  when derivatives are not overwritten.

### Added

- Fornberg non-uniform FD weights; dedicated second-derivative and mixed stencils;
  Fornberg one-sided boundary closures at orders 2/4/6 (`boundary_closure="matching"` default;
  `order_reduced` / `sbp` / `bc_aware` opt-in).
- Per-axis periodic FD wrap-around stencils (`PathBGridConfig.periodic` bool or sequence;
  JAX + Torch); never inferred. Spectral still requires all axes periodic.
- Weighted residual norms (trapezoid / user `point_weights`) with configurable safeguard
  (`safeguard_percentile` default **95**, or `max` / `worst_region`).
- Opt-in `safeguard_error_aware` (order-/dual-spacing ε); documented with A4/A5 evidence,
  **not** the 2.0 default.
- Safeguard diagnostic warnings when residual max / worst-region would drop below High
  while the percentile safeguard stays High, and when boundary-stencil spike fractions
  are material (notes coincidence with derivative-error / resolution-sensor flags).
  Diagnostics never change tiers.
- Curvilinear / polar helpers in `moju.monitor.curvilinear` (explicit API; no auto Path B).
- Resolution sensor diagnostic (`resolution_sensor=True`; never changes tiers), including
  a Nyquist / grid-scale energy warning (threshold **0.05**).
- Dual-spacing derivative-error method; analytic Couette / NS helpers.
- Torch Path B `fd_order` / `fd_order_time` (default 4) and FD stencil parity helpers.
- Migration guide and Phase A–A5 impact reports.

### Changed

- Default Path B fill accuracy (order 4) and default residual reduction (weighted + p95).
- Matching second-derivative boundary Fornberg width is `order + 2` so boundary order
  matches the interior (Phase A5).
- Docs: `getting_derivatives_right.md`, `VERSIONING.md`, `ROADMAP.md`, `CITATION.cff` (2.0.0).

### Migration

- Reproduce 1.x: `PathBGridConfig(fd_order="legacy", fd_order_time="legacy")` and
  `weighted_norms=False`, or pin `moju<2`.
- Noisy field exports: prefer supplied derivatives or `fd_order=2`; avoid `fd_order=6`.
- Paper Path B with supplied `T_xx`: still High under 2.0; FD refill comparisons are in the
  impact report.
- Always declare periodic axes; misdeclaring a periodic axis as bounded inflates
  boundary residuals.

### Known limitations

- Curvilinear grids are not auto-selected by Path B; call `moju.monitor.curvilinear` explicitly.
- Weighted scoring requires inferable structured coordinates or user `point_weights`.
- **Safeguard detection floor:** violations on fewer than about **5%** of points may not
  lower the tier under p95; use `eval_mask` or region scoring for small critical regions.
  Narrow Gaussians are not caught by the resolution sensor.
- **Coarse bounded Path B grids:** boundary rows can approach the p95 tail and lower tiers
  on clean data; prefer finer grids, supplied derivatives, or a boundary-band `eval_mask`.
- Region-aware boundary thresholds, revisiting error-aware / higher default percentile,
  element-wise polynomial differentiation, and weak-form residuals are deferred to 2.1
  ([`ROADMAP.md`](ROADMAP.md)).

## [1.4.0] - Unreleased

There are no breaking changes relative to 1.3. Diagnostics add optional report sections and
warnings; they never change tier cutoffs. Omitting the new kwargs preserves 1.3 behaviour.
Superseded for defaults by 2.0.0; 1.4 features remain in 2.0.

### Added

- **Per-term residual breakdown.** Every law that runs contributes `term_breakdown` on the
  log entry and audit report (term RMS/max, residual RMS/max, residual / largest term,
  and the law `scale_k`). Also rendered in the PDF report.
- **Derivative metadata and consistency checks.** Optional `derivative_metadata` on
  `compute_residuals` records source, method/stencil order, spacing, evaluation time, and
  time stencil. Mixed evaluation times or time derivatives without a stencil emit
  `diagnostic_warnings` only (no tier change). Extended provenance is stored as
  `derivative_provenance_ext`.
- **Opt-in derivative-error estimation.** `estimate_derivative_error` / `state_pred_alt`
  and `derivative_error_threshold` (default 0.5) produce per-key error estimates and a
  per-law `residual_may_be_dominated_by_derivative_error` flag. Flags only.
- **Selectable FD stencil order.** `PathBGridConfig.fd_order` and `fd_order_time` accept
  2, 4, or 6. In 1.4 the default remained `None` (legacy `jnp.gradient`).
- **Evaluation-point masking.** Optional `eval_mask` excludes points from RMS/max for that
  call; mask statistics appear under `eval_mask` in the report. `boundary_distance_mask`
  helper included.
- **Analytic NS helpers and docs.** `moju.monitor.analytic_flows` (Taylor–Green 2D,
  Kovasznay), `docs/getting_derivatives_right.md`, and
  `examples/cookbook_taylor_green_diagnostics.py`.

## [1.3.1] - 2026-10-04

There are no breaking changes. Existing specs and report schema `1.0` stay valid.

### Fixed

- **Traceable built-in law scale recipes.** Incompressible continuity, and every other built-in term-balance recipe, reduced its scale with `float()` and `math.isfinite`. That broke JAX tracing, so `evaluate` scored same-shaped candidates on the per-candidate loop. The reductions now stay on `jax.numpy`, in the same style as `term_max_rms`. Scores are unchanged.

## [1.3.0] - 2026-10-04

There are no breaking changes. Existing specs, hooks, and report schema `1.0` stay valid.

### Added

- **Named law registry.** `register_law`, `get_law`, `list_laws`, and `unregister_law` name a governing residual the same way `register_model` names a constitutive model. A spec can be `{"name": "heat_1d"}`; `required_keys` fills a missing `state_map`. An explicit `state_map` is kept as written. Optional scale, time-scale, and implied-check hooks live on the law record and leave with `unregister_law`. Third-party packages publish laws through the `moju.laws` entry-point group. Log entries and audit reports include optional `law_sources` (`builtin`, `registered`, `entry_point`, or `spec_fn`). `REPORT_SCHEMA_VERSION` stays `1.0`.

## [1.2.0] - 2026-10-03

### Added

- **Typed specs and versioned reports.** `LawSpec`, `GroupSpec`, `ConstitutiveCustomSpec`, `BoundCheck`, `Scoring`, and `KeyDeclaration` are accepted anywhere a spec dict was. Audit reports include `schema_version`, `moju_version`, and `tier_definition`.
- **Extension registry.** `moju.registry` registers constitutive models and dimensionless groups by name. Third-party packages can publish them through the `moju.models` and `moju.groups` entry-point groups.
- **Custom-law hooks.** `register_law_scale_recipe`, `register_law_time_scale`, and `register_law_implied_check`, plus `LawImpliedCheck` and `implied_by_projection`.
- **`derivatives="supplied_only"`.** Every derivative a law needs must be supplied. The log, the report, and the PDF record derivative provenance.
- **`Scoring` and `BoundCheck`.** Declared scales and metrics, and inequality checks logged as `constitutive/bound/<name>/violation`.
- **`moju.monitor.evaluate`.** Scores a batch of candidate states and does not modify `engine.log`. Same-shaped candidates are scored in one `jax.jit` / `jax.vmap` call, and each report has `execution="batched"`. Mismatched shapes, an untraceable callable, and derivative fill (`auto_path_b_derivatives` or `fill_law_fd`) keep the per-candidate loop, and each report has `execution="loop"`. `derivatives="supplied_only"` still raises `MissingSuppliedDerivativeError` before any report when a required derivative is missing.
- **`scale_source="user_recipe"`.** A law scaled by a user-registered or spec scale recipe reports that source instead of `"auto"`.
- **PyTorch parity for custom laws.** `TorchResidualEngine` resolves a spec `fn`, runs `constitutive_custom` and `BoundCheck`, and forwards scoring, bound checks, and `derivatives` into `audit()`.

### Changed

- **DLPack handoff.** `wrap_law_torch` no longer uses `jax2torch`. Tensors cross the JAX/PyTorch boundary through DLPack, including dict and tuple arguments. The `torch` extra is `torch>=2.0` and does not install a CUDA jaxlib. A CPU tensor stays on CPU. A CUDA tensor stays on that GPU when `jax.devices("gpu")` has a device at the same index, which requires a CUDA jaxlib such as `jax[cuda12]`; the result and backward gradients come back on that same CUDA device. If the tensor is CUDA and this JAX install has no matching GPU, or the tensor is on Apple MPS, the call copies to CPU, runs there, copies the result back, and warns once per process. Mixed torch devices in one `wrap_law_torch` call raise `ValueError`. `TorchResidualEngine.compute_residuals_torch` no longer copies the whole state to CPU before the pipeline; device placement is decided inside `wrap_law_torch`.
- **JAX floor.** `jax` and `jaxlib` now require `>=0.4.32`, the release that accepts the DLPack `__dlpack__` protocol. Python `>=3.10` is required (3.9 is no longer tested).

### Fixed

- **Custom time scale.** `time_scale="custom"` without `t_ref_override` and without a law `t_ref` hint raises `ValueError` instead of `IndexError`.
- **Dimensional L/U scaling** for Path B state in physical units.
- **`moju[torch]` on current JAX.** The `jax2torch` 0.0.7 bridge failed against JAX releases that reject DLPack capsules.

### Breaking

- An unknown constitutive model name now raises instead of being skipped.
- `jax2torch` is no longer installed by `moju[torch]`.
- Python 3.9 is no longer supported.

## [1.1.4] - 2026-10-02

### Added

- **`CONTRIBUTING.md`** and a pull request template: contributions are made under the MIT license and require a Developer Certificate of Origin `Signed-off-by` line.
- **README:** "What Moju Is" (scope, 22 laws, 11 with law-linked constitutive audits, four admissibility tiers), "What a tier means", "How to Cite", "Contributing", and "Development" sections.
- **PyPI project URLs:** `Citation` link to `CITATION.cff`.

### Changed

- **Attribution:** copyright holder is now Ifimo Global Solutions LLC (dba Ifimo Lab, Ifimo Analytics); package authors and maintainers, documentation site footers, README, and the PDF audit report footer now read "Developed by Ifimo Lab, a DBA of Ifimo Global Solutions LLC".
- No changes to audit logic, APIs, or dependencies.

## [1.1.3] - 2026-07-24

### Added

- **`Models.kinematic_viscosity_from_re(U, L, re)`** — catalog \(\nu = U L / \mathrm{Re}\) (same coefficient as `Laws.burgers_equation`).
- **Spectral Path B spatial derivatives** — opt-in periodic Fourier fill via `PathBGridConfig(diff_method="spectral", periodic=True)` or `fill_path_b_spectral(...)`. Reuses `LAW_FD_RECIPES`; temporal `dt`/`dtt` remain FD. Bare `auto_path_b_derivatives=True` stays FD. Torch: `fill_path_b_derivatives_torch(..., diff_method="spectral", periodic=True)` and `TorchResidualEngine(path_b_diff_method=..., path_b_periodic=...)`. Docs: `docs/path_b_derivatives.md`. Cookbook: `examples/cookbook_path_b_spectral_burgers.py`.

### Changed

- **Burgers law-linked implied audit** now uses **`kinematic_viscosity_from_re`** (implied **ν** via last-axis LSQ projection) instead of **`dynamic_viscosity_from_re`**. Residual key: `constitutive/kinematic_viscosity_from_re/law_burgers_equation/implied_delta`. NS/Stokes μ implied rows are unchanged.

### Breaking

- Burgers implied constitutive key renamed from `.../dynamic_viscosity_from_re/law_burgers_equation/implied_delta` to `.../kinematic_viscosity_from_re/law_burgers_equation/implied_delta`. Update callers that hard-code the old basename.

## [1.1.2] - 2026-06-03

### Fixed

- **PyPI README:** Notebook and repo links in the Colab table (and other README paths) use absolute GitHub URLs so they work on https://pypi.org/project/moju/ (relative links previously 404'd).

## [1.1.1] - 2026-06-03

### Changed

- **Publication metadata (Zenodo).** Canonical preprint on [Zenodo](https://zenodo.org/records/20519331) (PDF only); added `CITATION.cff` and [docs/paper_metadata.md](docs/paper_metadata.md). Path A notebook renamed to `moju_slab_cooling_paper.ipynb`; user-facing docs no longer reference arXiv.
- **PyPI:** `project.urls.Paper` points to the Zenodo record; install `moju==1.1.1` for this metadata-aligned release.

## [1.1.0] - 2026-05-30

### Added

- **`export_monitor_log()`** — standalone export for monitor logs with **`scope="visualize"`** (plot bundle matching `visualize()` training/eval rules), **`scope="audit"`** (full-log `steps` / `series` / audit-compatible `summary`), or **`scope="both"`**. Helpers: **`get_monitor_log_export()`**, **`monitor_log_export_to_jsonable()`**, **`monitor_log_export_to_bundle()`** (rehydrate numpy for Plotly). Optional **`enrich_log=True`** writes per-step scores onto log entries. Does not change **`audit()`** or **`visualize()`**.

- **Auto law `scale_k` (default).** `law_scale_mode="auto"` (default) sets governing **laws/** `scale_k` from term-balance RMS (`moju.monitor.law_scale_recipes`); `"fixed"` keeps **`≈ 1e-2`**. Log **`scale_source`** per key. Closure **`implied_delta` / `ref_delta`** stay fixed **`≈ 1e-2`**.

- **Path B dimensional ND.** `state_units="dimensional"` infers **`NondimScales`**, runs groups on physical state, then **`dimensional_to_nd`** before laws/FD. **`MonitorConfig`**: `law_scale_mode`, `state_units`, `nondim_scales`. Studio Run tab: **State in physical units (SI)** checkbox.

- **`audit_meta(log)`** — plain-language explainer for scaling and nondimensionalization (`build_audit_meta`, `format_audit_meta_plain_summary`). Attached as **`report["audit_meta"]`** from **`audit()`**; log entries include **`monitor_settings`**. Moju Studio Dashboard expander **How scoring was calibrated**; audit PDF section **Scoring calibration**.

- **Paper and demo notebooks (repo).** Path A arXiv slab-cooling notebook (`examples/Notebooks/moju_slab_cooling_arxiv.ipynb`), Path B instant-audit notebook (`examples/Notebooks/media/moju_slab_cooling_path_b.ipynb`), Open in Colab badges, generic **`export_state_bundle()`** helper for state JSON zips, bundled wide2 demo zips, and **`reference/32x32x32_opt/`** paper audit artifacts.

### Changed

- **Install profiles simplified.** Core **`pip install moju`** now includes **Plotly** (`visualize()`) and **ReportLab** (PDF export). Optional extras: **`moju[io]`** (science file loaders for `state_ref`), **`moju[studio]`** (Streamlit app), **`moju[torch]`** (PyTorch). Legacy extras (`viz`, `report`, `ref_*`, `standard`, `studio-science`, `units`) removed. **optax** is not bundled — install separately for training demos.

- **Constitutive Consistency plot max-delta annotation** uses two decimal places for percent (e.g. `max 0.05% Δ @ x=0.1`).

- **Constitutive Consistency plot y-axis shows at least ±1.5% around the model curve** (was ±1%), with expansion when the implied line exceeds that window so violations remain visible. Acceptability band fills stay at ±0.1/0.5/1%.

- **Constitutive Consistency plot slice selection aligned with worst-point audit.** Time and spatial row picks now default to the slice that maximises **max |δ|** (same fractional error as audit **`r_max`**), with automatic fallback to **mean |δ|** when the max slice is degenerate (mostly NaN or dominated by a single collocation spike). Subtitle/title note mean fallback when it occurs (e.g. `mean slice (max degenerate)`). Steady-state 1-D data unchanged. Replaces the prior mean-only worst-slice rule; still selects worst time rather than last `t` for transient data.

- **`DEFAULT_NONDIM_R_NORM_SCALE_K`** set to `1.0×10⁻²`: the default `scale_k` for `R_norm = R_eff / scale_k` on laws and nondimensional **implied_delta** / **ref_delta** keys. Affects numeric admissibility thresholds and `r_ref` overrides at default `scale_k`.

- **Split admissibility metrics for constitutive closure.** **`implied_delta`** and **`ref_delta`** admissibility is scored from **worst-point** **`r_max = max |δ|`**, not RMS; logged **`rms`** and **`build_loss`** are unchanged (still RMS **R_eff**). Constitutive **category** score uses **minimum** (not geometric mean) when worst-point closure keys are present. Each **`compute_residuals`** log entry adds sparse **`r_max`** for ND closure keys; **`per_key_report`** adds **`admissibility_metric`**, **`score_for_admissibility`**, and optional **`r_max`**. Legacy logs without **`r_max`** fall back to RMS for closure admissibility. Dashboard Summary and audit PDF **constitutive closure summary** lead with worst-point error; README and **`docs/monitor_training_vs_eval.md`** document the split.

- **Admissibility tier cutoffs realigned with constitutive bands.** `admissibility_level` / `is_high_admissibility` now use cutoffs derived from ±0.1 % / ±0.5 % / ±1 % fractional closure bands at default `scale_k = 1e-2`: **High ≥ ~0.909**, **Moderate ≥ ~0.667**, **Low ≥ 0.50** (replacing **> 0.95**, **≥ 0.75**, **≥ 0.50**). Constitutive Consistency/Divergence visual bands tightened from ±1/5/6 % (histogram ±1/5/10 %) to **±0.1/0.5/1 %**. Plotly dashboard Summary and audit PDF add a **constitutive closure summary** sentence when `implied_delta` keys are present.

- **``R_eff`` default (logged ``rms`` / ``build_loss``):** **`R_EFF_Q_POWER`** defaults to **`0.0`**; **`rms`** is **R_eff** = sqrt(mean(r^2)+delta^2) (**RMS_delta**) without the imbalance factor **Q**. For **R_eff = RMS_delta * Q^p** (e.g. former default **p** = **2**), call **`moju.monitor.configure_r_eff(q_power=2.0)`** once at process start; **Torch** **`moju.torch._r_eff`** mirrors the exponent when PyTorch imports.

- **Constitutive `implied_delta` is now the model-normalised fractional residual.** For every constitutive audit row (catalog and law-linked), the array fed to `R_eff` / `R_norm` / admissibility is now `delta = (F(pred) - implied) / (|F(pred)| + eps)` with `eps = 1e-30`, element-wise across scalar / vector / tensor predictions. This is the same array shown in the constitutive **Divergence** and **Consistency** plots, so what is plotted is what is scored. With the default `scale_k = 1e-2`, a 1 % RMS fractional residual lands at admissibility ≈ 0.5. Vector and tensor implied terms (Hooke's stress, mass-compressible density, turbulent viscous acceleration, NS / Stokes / Burgers μ) remain supported via approximate direct-field reconstruction; the fractional formula broadcasts element-wise. The symmetric `(pred - implied) / (eps + |pred| + |implied|)` form, balance mode (`implied_balance_fn`), and the `implied_delta_ref_key` audit field are removed. `ref_delta` keeps its symmetric / reference normalisation.

- **Training-mode Governing and Constitutive per-key residual time-series plots now show R_eff** (raw effective residual) instead of R_norm. Y-axis label is `Effective residual (R_eff)` (linear) or `log10(R_eff + ε)` (log); hovertemplates read `R_eff=…`. Within each category, the worst-violation marker now ranks by terminal `R_eff` instead of `R_norm`. The **eval combined bar chart**, KPI scorecards, category-breakdown bar chart, admissibility scores, and `R_norm`-based reductions are unchanged.

- **Spatial residual heatmaps (training row 5 and eval row 4) always plot per-point `|r|`** — the same per-point quantity whose RMS feeds `R_eff` — so they are R_eff-aligned. The `spatial_normalize` keyword is **removed** from `visualize()`, `build_monitor_visualize_bundle()`, `build_visualize_bundle()`, and `build_spatial_rnorm_panels_from_residuals()`. Default behavior plots per-point `|r|`; the kwarg is no longer accepted.

### Removed

- **Public API:** `moju.monitor.apply_closure_discrepancy_normalize` and `moju.torch._closure.normalize_discrepancy_torch` (helpers for the old symmetric normalisation). The remaining `ref_delta` normalisation is inlined in `compute_ref_delta` / `compute_ref_delta_torch`. `AuditSpec.implied_delta_ref_key` is also removed; passing it to `AuditSpec.from_dict` raises `ValueError`.

## [1.0.2] - 2026-05-13

### Changed

- Refreshed the PyPI-facing README with concise SciML / Physics AI positioning and a minimal Path B 1D slab cooling quickstart that includes `visualize(...)`.
- Updated GitHub Pages landing and overview docs to match current monitor behavior, training/eval semantics, and law-linked implied audits.
- Highlighted the new `moju.torch` subpackage in public docs and PyPI metadata.
- Updated Studio and focused docs to remove stale active scaling/π-constant messaging outside migration/history notes.

## [1.0.1] - 2026-05-13

### Fixed

- **`coord_snapshot` (meshgrid PATH A):** When merged state exposes flattened **ij-indexing** **(t, x)** collocation grids, **`_coord_snapshot_from_merged`** records **`x_grid`**, **`t_grid`**, and **`grid_shape`** so downstream consumers can reconstruct a **2-D** layout aligned with **`(n_t, n_x)`** fields (`moju.monitor.auditor`).
- **Constitutive divergence / dissonance (Plotly):** **`visualize`** paths **`_prepare_spatial_divergence`**, **`prepare_constitutive_model_implied_vs_x_embed`**, **`_closure_coords_for_reduce`**, and **`_coord_vector_for_axis`** use those grids to **reshape** 1-D **`closure_debug`** tensors to **heatmap** form and apply the correct **last-**`**t`** slice for **dissonance** line profiles; heatmap axes resolve to **spatial** vs **time** coordinates where possible (`moju.monitor.visualize_constitutive`).
- **Dissonance abscissa:** **`infer_divergence_abscissa`** prefers **`coord_snapshot`** **`*_grid`** vectors so the dissonance plot’s horizontal axis stays on **physical length** (**`[0, L]`** mapping via **`_x_abscissa_0_to_L`**) consistent with neighboring spatial heatmaps, instead of collapsing to sample index.

## [1.0.0] - 2026-05-07

First **stable / production** release on PyPI (`Development Status :: 5 - Production/Stable` in `pyproject.toml`). This begins the **`moju` 1.x** line: **minor** and **patch** releases within **1.x** aim to stay backward-compatible unless documented otherwise — see **[VERSIONING.md](VERSIONING.md)**.

### Removed

- **Scaling / similarity audit removed:** `MonitorConfig.scaling_audit`, π-constant law defaults (`pi_constant_*`), `AuditSpec` fields `invariance_pi_constant` / `invariance_compare_keys` / `invariance_scale_c`, and modules/helpers `law_group_defaults`, `pi_constant_recipes`, `build_residual_engine_for_pi_constant_eval`, `merge_scaling_audit_with_pi_law_defaults`, `list_pi_constant_group_names`, `LAW_PRIMARY_PI_GROUPS`, `resolve_pi_groups_for_laws` are removed. Law-linked implied diagnostics emit **constitutive** rows only. `MonitorConfig.from_dict` and `AuditSpec.from_dict` raise **`ValueError`** if removed keys are present. `list_scaling_closure_ids()` remains as an alias to discover registered **`Groups.*`** names for **`groups`** specs. Eval **`visualize`** uses **two** KPI cards (Governing, Constitutive). Legacy audit logs may still contain **`scaling/...`** keys; `audit()` still buckets them for old sessions.

- **`R_REF_*`** / **`uniform_r_ref_for_log_rms_keys`** removed from the public **`moju.monitor`** API; use **`audit(..., r_ref=...)`** for per-key scale overrides.

### Changed

- **Monitor `run_mode`:** `ResidualEngine.compute_residuals(..., run_mode="training"|"eval")` defaults to **`"training"`**. In training mode, **`state_ref` is ignored** for **`ref_delta`** and **`data/`** pred−ref. Use **`run_mode="eval"`** for those comparisons. Log entries record **`run_mode`**; **`audit()`** adds **`monitor_run_mode`**. **Overall admissibility** is **laws + constitutive** (geometric mean) for **training** steps; for **`run_mode="eval"`** it is the geometric mean of finite present category scores (**laws**, **constitutive**, **`data`**, and legacy **`scaling`** if old logs contain `scaling/...` keys). Legacy logs **without** **`run_mode`** use the geometric mean over all present categories.

- **Logged `rms` / `build_loss`:** Per-key **`rms`** in `compute_residuals` logs is **R_eff** = √(mean(r²)+δ²)·**Q**^**p** with **δ²** = **`R_EFF_RMS_JITTER_SQ`** (not plain RMS(r); jitter smooths AD at **r = 0**). **Q** = RMS(m)/mean(m), **m_i** = √(r_i²+ε²); **Q = 1** when |r| is uniform across collocation points or for single-point tensors. **p** = **`R_EFF_Q_POWER`** (**2.0** in `moju.monitor.auditor`). **R_norm** = **R_eff**/scale_k and admissibility **1/(1+R_norm)** are unchanged in form. Default **`scale_k`** for **laws/** and nondimensional **implied_delta** / **ref_delta** is **`DEFAULT_NONDIM_R_NORM_SCALE_K`**.

- **Plotly `visualize`:** Default spatial heatmap colorscale is **Viridis** (not Jet). **`show_branding=False`** by default (opt-in watermark). Eval logs with **`run_mode="eval"`** use a title subtitle explaining missing roll-up overall instead of **N/A** boilerplate. **`dashboard_mode="dash-tabs"`** eval **KPI** tab shows **category indicators** and a **`run_mode`** caption. New options: **`visualize_layout="split"`** (returns **`monitor`** + **`worst_keys`** table), **`worst_keys_top_n`**, **`density`**. Forensic heatmap tab uses the same default colorscale. Training and eval use **two** KPI cards (Governing, Constitutive); **`mode="test"`** remains an alias for **`eval`**.

- **PDF `write_audit_pdf`:** Training-style reports (**`monitor_run_mode == "training"`**) omit scaling/data sections and add a short note pointing to eval. When overall score is non-finite (e.g. eval), the **Overall** headline block is omitted and a short note is used instead.

- **Moju Studio Audit page:** Eval (or non-finite overall) omits the single overall line in favor of a caption; JSON snippet uses **`"N/A"`** for overall when appropriate.
## [0.6.1] - 2026-04-04

### Changed

- **Admissibility level bands:** `admissibility_level` (and per-key `admissibility_level` in `audit` / logs) now uses four tiers on the score in **`[0, 1]`**: **&lt; 0.5** Non-Admissible; **0.5–0.75** Low Admissibility; **0.75–0.95** Moderate Admissibility; **&gt; 0.95** High Admissibility.

- **Plotly `visualize` (single-figure):** **Enterprise header:** **Overall admissibility (final)** is merged into **`layout.title`** under the main title with **`<br>`** and extra margin between main title and subtitle. Resolved **`figure_title`** strings get **first-word capitalization** via **`_visualize_capitalize_first_word`** in **`auditor`**. Default test-mode title is **State Prediction Audit**. KPI category labels (**Governing / Constitutive / Scaling Score**) use a larger Indicator **`title`** font (**13px**). When **`figure_title`** is empty, only the overall line is used as the title. **Tuned margins**, KPI and chart **`row_heights`**, **`vertical_spacing`**, and **`horizontal_spacing`** between subplot pairs; training canvas taller than test (~**1017px** vs **924px**) for more chart area while keeping the same inter-row spacing fraction; **`update_xaxes(automargin=True, title.standoff)`** for label clearance. **Three KPI cards** on a centered row-2 grid (**cols 2, 4, 6**). Stray subplot titles for **Governing / Constitutive / Scaling / Duality Score** are stripped. **Spatial row heatmaps** share **`zmin`/`zmax`** in display space (log or linear R_norm). Category breakdown **reference line at 95%**; header status tags (**HIGH** / **MODERATE** / **LOW** / **NON-ADM**); **Primary Issue** when a category is below the threshold; centered summary block with left-aligned text. Test-mode combined residual bars use a **semilog** y-axis on **R_norm + ε** when **`r_norm_scale="log"`**. Right-column y-axes on outer edge where appropriate; category breakdown y labels on the left with wrapped tick text. Heatmap hovers label **`z`** with the **residual key** (no duplicate key line). `format_admissibility_status_label` (e.g. Moju Studio captions) matches **`admissibility_level`** phrasing.

- **Plotly heatmap color scales:** **Forensic** dash-tab heatmap and **Studio** spatial card heatmaps (and 3D volume cards via **`cmin`/`cmax`**) use **data-driven** color limits from the plotted residual values where applicable.

- **Plotly `visualize` dashboard:** Spatial heatmaps default to **Jet** (optional ``spatial_heatmap_colorscale`` override); training row shows **Overall Admissibility** vs step as a single solid **black** line on a **`plotly_white`** panel (full-domain white underlay under the trace); dash-tab **forensic** heatmap uses the same colorscale parameter.

- **Plotly `visualize` (single-figure, test mode):** **Four-row** grid: row 3 is **Category Breakdown** (left) and **Normalized Residuals** — one **`go.Bar`** for all **`bar_keys`** in user order with **per-key colors** (**`_residual_color_from_key`**: laws, constitutive, scaling/groups, data, other). Separate Governing/Constitutive residual rows are removed; **spatial** panels use **row 4** (heatmap **`meta.subplot_row`** updated accordingly). Training single-figure layout is unchanged (**five** rows, spatial on row 5).

- **Plotly `visualize` light-only enterprise styling:** Monitor figures always use **`plotly_white`** with white plot areas, major grids on cartesian panels (trend, category breakdown, residuals, test-mode bars), softer slate axis lines, unified **`Inter, ui-sans-serif, system-ui`** typography, and matching Studio card figures. **`theme`** must be **`"light"`**; **`theme="dark"`** is removed.

- **Plotly `visualize` trend + heatmaps:** Training **Overall Admissibility** uses a **black** trend line, **`plotly_white`** / white plot background, and an explicit **full-domain white `add_shape`** under the line (no pink high-variance background tint—visual parity with residual panels). Heatmap **colorbars** use **`align_heatmap_colorbars_to_subplot_domains`** with **x-domain inset** on **both** left and right spatial panels so the bar stays inside the cell (same gap constants), including **forensic** and **Studio** cards (`Heatmap` **`meta`** carries subplot row/col).

- **Plotly monitor report redesign:** `visualize(..., backend="plotly", dashboard_mode="single-figure")` now renders a structured **Physics Admissibility Report** with a hierarchy for header/status, KPI cards, admissibility trend, sorted category breakdown with trust threshold, residual diagnostics (worst-violation emphasis), spatial residual fields with shared colorscale, and an actionable summary block. Training and test modes share a consistent visual language (theme tokens, typography, watermark, hover metadata including `scale_k`) while preserving mode-specific data semantics.

## [0.6.0] - 2026-03-27

### Changed

- **`visualize` Matplotlib dashboards removed:** Interactive dashboards use **Plotly** only (`backend="plotly"`, default). **`backend="none"`** skips rendering. **`backend="matplotlib"`** raises **`ValueError`**. The **`moju[viz]`** extra installs **plotly** only (no matplotlib). If Plotly is not installed, **`visualize`** returns **`None`** (unchanged).

- **Constitutive/scaling `implied_delta` and `ref_delta`:** Always **nondimensional** (symmetric discrepancy, optional `|ref|` denominator via `implied_delta_ref_key` / `ref_delta_ref_key` or `{output_key}_ref`). Dimensional raw-difference behavior and its configuration **are removed**. See `moju.monitor.closure_registry.apply_closure_discrepancy_normalize`, README “Residual conventions”, `docs/law_implied_audits.md`.

- **`Laws.schrodinger_steady`:** Signature is now `(psi_laplacian, V, E, psi, sch_kin_l2)` with `psi_laplacian = L²∇²ψ` and `sch_kin_l2 = 2mL²/ℏ²` from `Groups.schrodinger_kinetic_length_squared`. Residual: `-psi_laplacian + sch_kin_l2 * (V - E) * psi`. Law FD (`law_fd_recipes`) multiplies the grid Laplacian by `L**2` when `L` is in merged state/constants. Replaces `(…, m, h_bar=…)`.

- **Audit admissibility:** Per-category geometric mean requires **every** per-key admissibility in that category (`laws` / `constitutive` / `scaling` / `data`) to be finite; otherwise the **category score is 0** and overall admissibility becomes **0** (Non-Admissible). Per-key scores remain non-finite where RMS/R_norm are invalid; **`admissibility_level`** still returns **Unknown** for those keys. **RMS** (`_rms_scalar`) and weak-form closure RMS use **NaN-tolerant** reductions (`nanmean` / `nansum`); π-constant scale uses `nanmean` on absolute compare values.

### Added

- **π-constant recipes** for **`Groups.poisson_rhs_pi`** and **`Groups.schrodinger_kinetic_length_squared`** (registry parity with `GROUP_FNS`).

- **Law-linked implied audits:** `moju.monitor.law_implied_diagnostics` prepends `constitutive_audit` / `scaling_audit` rows for selected laws (e.g. `fourier_conduction` → `thermal_diffusivity` vs α from `T_t`/`T_laplacian`; `fick_diffusion` → `fo_mass`; `wave_equation` → `st_wave`; `advection_diffusion` → `pe`; Navier–Stokes / Stokes / Burgers → `re` when `rho`, `μ`, … are in state). Unique log keys via `residual_basename`; optional `include_ref_delta` (default true) gates `ref_delta` when `state_ref` is set. `MonitorConfig.law_implied_audits` (default true) and `ResidualEngine(..., law_implied_audits=...)`. Studio `build_studio_auto_fragment` prepends the same rows and sets `law_implied_audits: true`; dependency planner uses `effective_audit_specs_for_fragment`. Docs: `docs/law_implied_audits.md`. Tests: `tests/test_law_implied_diagnostics.py`.
- **Moju Studio — model-derived derived state:** [`studio_model_derived_registry`](apps/moju_studio/studio_model_derived_registry.py) + `enrich_fragment_from_model_audits()` appends ordered derived-state preprocessing steps on **`MonitorConfig`** when a constitutive audit matches a hand-maintained bridge (first entry: **`thermal_diffusivity`** → `alpha = k/(rho*cp)` for any **`groups`** spec that needs `alpha`, e.g. **`fo`**). Applied on Run and Dependency preview after config merge. Tests: `tests/test_studio_model_derived_registry.py`.
- **Derived state DSL:** `exp` and `pow` nodes in the monitor derived-state expression package for nonlinear material laws (e.g. Arrhenius-style factors). **Moju Studio README** documents **Fourier conduction** (`fo` / `alpha`); Audit **Config** captions point to it.
- **Ordered derived-state preprocessing (Phase B):** ordered `{"output_key", "expr"}` steps on **`MonitorConfig`**, evaluated **before** `groups` / Path B FD / laws using a JSON-safe expression DSL. `ResidualEngine.required_state_keys` and Studio dependency planning union `ref` dependencies and exclude keys produced by those steps. Studio auto fragment + JSON override support the same field. Tests under `tests/` cover derived-state preprocessing.
- **Moju Studio — Audit Data tab:** expander + caption suggesting expected **`T`** / coord shapes (`n_t`, `n_x`, …) from **sidebar Path B — FD grid** (spatial dimension, steady/transient, meshgrid vs separable).
- **Moju Studio — implied dimensionless groups:** `build_studio_auto_fragment` prepends `groups` specs so law arguments that match a registered `Groups.*` name (e.g. `fo`, `re`, `pe`, `da`, `eu`, `ec`, `fo_mass`, `kL` via `wavenumber`) are computed from primitive state/constants before laws. For `advection_diffusion`, `re`, `pr`, and `pe` are injected in dependency order. User-selected scaling groups with the same `output_key` replace the implied row. See `apps/moju_studio/studio_implied_groups.py` and `collect_group_output_keys_from_fragment` in the dependency planner (keys satisfied by `groups` are not flagged as missing NPZ keys).
- **Moju Studio — dependency planner:** `apps/moju_studio/studio_dependency_planner.py` derives required state keys and law-FD prerequisites from the merged config fragment; **Config** tab **Dependency preview** expander; **Run** preflight + downloadable checklist append planner markdown (`preflight_checklist_with_dependency_plan`, `dependency_plan_for_path_b_run`). Built-in **NPZ key aliases** (e.g. `temperature` → `T`) with warning text. Tests: `tests/test_studio_dependency_planner.py`.
- **Test:** `fill_path_b_derivatives` + `fill_law_recipes` fills `T_laplacian` for `fourier_conduction` from `T` and `x` on a 1D meshgrid (`tests/test_law_fd_recipes.py`).
- **`ResidualEngine.clear_log()`** — clear logged steps and reset the step counter between runs.
- **`moju.monitor.visualize_labels`** — `pretty_residual_key`, `pretty_category_name` for publication-style residual and category labels.

### Fixed

- **`Laws.fourier_conduction`:** **`alpha = fo*L²/t`** now **broadcasts** over trailing spatial axes when **`t`** is **`(n_t,)`** and **`T_t`** / **`T_laplacian`** are **`(n_t, n_x, …)`**, fixing JAX **`ValueError: Incompatible shapes for broadcasting`** on **`alpha * T_laplacian`**. Test: `test_broadcasts_alpha_when_t_1d_and_fields_2d`.
- **Path B / law FD:** `_is_steady_leading_time_stack` now treats **square** `(n_t, n_x)` with `n_t == n_x` and matching `t(n_t,)` + `x(n_x,)` as a **time stack**, fixing misclassified 2D spatial Laplacian and `jnp.gradient` failures (`T_laplacian` for `fourier_conduction`). Test: `test_fourier_conduction_t_laplacian_square_nt_equals_nx_time_stack`.

### Changed

- **Moju Studio — Audit preflight:** Run and report warnings use the **dependency planner** (`missing_state_direct`, law/audit FD blocked lists) instead of comparing **`required_state_keys`** to **NPZ keys only** — avoids false “missing” for **`T_t`**, **`T_laplacian`**, **`fo`**, and Constants-only keys. Downloadable checklist **`[x]`** marks can include **NPZ ∪ Constants** when `available_keys` from the planner is passed (`format_planner_preflight_warning`, `preflight_engine_with_available_keys` in `studio_core`).
- **Moju Studio — scaling audits:** Inferred temporal prediction lists no longer treat mesh coordinates as extra prediction axes in ways that produced spurious temporal derivative keys when **`t`** is in NPZ. README: transient **`T`** / **`t`** shape note for law FD fill.
- **Moju Studio — group `output_key`:** User-selected **Groups** (auto builder) now default **`output_key`** to the **lowercase registry name** (`fo`, `re`, `pe`, …), matching **Laws.*** arguments and implied groups, so the dependency planner no longer asks for **`Fo`** when the law expects **`fo`**. Exceptions remain for curated keys (**`Nu`**, **`Pe_m`**, **`k_wave`**, …). README Config bullet updated.
- **Moju Studio / dependency planner:** When **`t`** is among **missing state keys**, the dependency plan markdown adds a note that **`t`** for **`Groups.fo`** / Fourier is usually the **mesh time coordinate** in **`state_pred`** (Path B **`key_t`**), not Constants. README + Audit captions updated similarly.
- **`ResidualEngine.compute_residuals`:** If a governing-law input is still missing after Path B FD + law-FD fill, **`KeyError` now appends** the recent `fill_path_b_derivatives` warning lines (e.g. missing `x`, Laplacian failures). **`law_fd_recipes`:** `T_laplacian`-style keys present in **constants** only as **`null` / placeholder strings** no longer block FD fill (constants-only real arrays still skip overwrite).
- **`PathBGridConfig` / FD:** `spatial_dimension="auto"` now treats steady **row-shaped** fields `(1, N)` as **1D** (same as `(N, 1)`), avoiding false 2D Laplacian paths that require `y`. Studio sidebar adds a short Laplacian troubleshooting caption and a **Path B FD messages** expander after Run (full `inferred` log + warning when Laplacian/law_fd lines appear).
- **Path B merge order (duplicate keys):** `state_pred` / group-built state now **wins** over **`constants`** when the same key exists in both (`compute_residuals` merged dict, `_build_state`, and `_merged` in `path_b_derivatives`). Previously constants could overwrite FD-filled tensors (e.g. a placeholder `T_laplacian: null` in Studio **constants** wiping a filled Laplacian), causing `KeyError` for laws.
- **Moju Studio — Audit:** **Law FD prerequisites** expander for selected laws (`studio_law_fd_hints`); **preflight `st.warning`** before `compute_residuals` on Path B when required keys are missing from `state_pred`; Expert JSON caption for FD primitives/coords.
- **`ResidualEngine` / laws:** Missing merged state keys for **governing laws** now raise **`KeyError`** with an extra sentence for derived-looking keys (`*_laplacian`, `*_grad`, `*_t`, `u_grad`) pointing to Path B FD + `LAW_FD_RECIPES`.
- **Moju Studio — Audit page:** Replaced the per-field simple builder with **allowlisted** multiselects (**Laws** = FD-supported subset, **Models** → constitutive audits, **Groups** → `groups` + scaling audits), **identity** `state_map` (NPZ/constants keys must match API argument names), optional JSON override, and **Expert** mode for full `MonitorConfig` JSON. **Run** tab defaults **`auto_path_b_derivatives`** and **`fill_law_fd`** to **on**. See `apps/moju_studio/studio_auto_config.py` and `tests/test_studio_auto_config.py`.
- **`visualize`:** Default **figure title** is mode-specific (training vs state-prediction test audit); larger title font in Plotly. Optional **`figure_title`** still overrides. Plotly titles may include an HTML **subtitle** with final overall admissibility and HIGH/MODERATE/LOW status.
- **`visualize`:** Replaced the old multi-panel dashboard with **training** vs **test** modes. **Training (multi-step):** top row = overall admissibility vs step (with last-point marker) and **horizontal category admissibility bars** (laws / constitutive / scaling); second row = three **Normalized Governing / Constitutive / Scaling** line panels (**`r_norm_scale="log"`** default: `log10(R_norm + ε)`; use **`"linear"`** for raw R_norm; `data/` keys omitted); optional full-width **spatial** row when **`spatial_law_panel`** is set. **Test / single-step training:** horizontal R_norm bars, same **category admissibility** bar panel, optional spatial. **Plotly** implements these layouts.
- **Plotly `visualize` (test, single-figure):** The combined **Normalized residuals (test)** bar chart with **`r_norm_scale="log"`** uses a **semilog Y-axis** (bar height = **`R_norm + ε`**, axis **`type="log"`**, power-style tick labels), not `log10` values on a linear scale.

### Removed

- **Spatial/temporal derivative-consistency closures** for constitutive/scaling audits and related legacy `AuditSpec` fields (`predicted_spatial`, `predicted_temporal`, weak-form closure options, and associated configuration removed from `AuditSpec.from_dict` validation). Path B FD remains for **registered law inputs** only (`fill_law_fd` + `law_fd_recipes`).
- **Standalone diagnostics Plotly API** (`moju.monitor.diagnostics_plotly` and exports): **`plot_moju_diagnostics`**, **`plot_diagnostics`**, **`diagnostics_data_from_log`**, **`list_diagnostic_plot_keys`**. Use **`visualize(..., backend="plotly")`** (or the diagnostics helpers) instead.

## [0.5.0] - 2026-03-21

### Added

- **Moju Studio (Streamlit):** optional app under `apps/moju_studio/` — upload `state_pred` / `state_ref` as `.npz`, **form builder** for laws/groups/constitutive/scaling audits (or full JSON), Path B / Path A shim, **PathBGridConfig** for FD, `audit`/`visualize` **r_ref** and weights, session log append + Plotly key subset redraw, **pred−ref** spatial view, preflight checklist download, optional **PDF ZIP** (`moju[report]`). **UX:** sidebar navigation + `page_link`, run **form**, **`st.status`** pipeline, **`st.toast`**, **`@st.fragment`** spatial/redraw, **`st.dialog`** clear-log confirm, RMS **`column_config`**, Plotly **`on_select`** where supported; **Quick start** / **Help** pages; repo-root **`.streamlit/config.toml`**. Requires **streamlit >= 1.33**. Install: `pip install "moju[studio,viz]"` (editable from repo). See `apps/moju_studio/README.md`.
- **Monitor `visualize` dashboard:** multi-panel matplotlib figure from engine logs alone—per-key RMS/admissibility, overall + category trajectories (including **data/** keys), heatmap, top R_norm keys, closure-type bars, omitted/inferred counts, twin RMS/R_norm, category radar, and per-category worst-key traces. Optional `r_ref` and `max_legend_keys`. **Audit** category scores now include **`data`** (geometric mean over `data/...` keys) so overall admissibility matches PDF groupings.
- **Monitor `visualize(..., backend="plotly")`:** interactive Plotly dashboard with the same panels (zoom/pan/hover). Install with `pip install plotly` or `pip install "moju[viz]"` (includes matplotlib + plotly). If plotly is missing, returns `None` like the matplotlib path without matplotlib.
- **Path B structured-grid FD:** `PathBGridConfig`, `fill_path_b_derivatives` in `moju.monitor` for finite differences on rectilinear grids. Optional `compute_residuals(..., auto_path_b_derivatives=True|PathBGridConfig)` with `fill_law_fd=True` fills **registered** missing `Laws.*` inputs. Tests: `tests/test_path_b_derivatives.py`, `tests/test_law_fd_recipes.py`.
- **Path B law FD (optional):** `fill_path_b_derivatives(..., fill_law_recipes=True, laws_spec=...)` and `compute_residuals(..., auto_path_b_derivatives=..., fill_law_fd=True)` fill **registered** missing `Laws.*` inputs (e.g. `phi_laplacian`, `u_grad`, `T_t`) from primitives on the same structured grid (`moju.monitor.law_fd_recipes`, `list_law_fd_supported_laws()`). Rectilinear 2D/3D meshgrid coordinates are detected for JAX-compatible spacing. Tests: `tests/test_law_fd_recipes.py`. Example: `examples/cookbook_path_b_fd_law_laplace.py`.
- **Constitutive `implied_delta`:** optional `AuditSpec.implied_value_key` or `implied_fn(merged_state, constants)`; residual `F(pred args) − implied`, omitted when implied is missing (same as other closures). `ref_delta` no longer requires `predicted_spatial`/`predicted_temporal`. Helper `audit_spec_to_engine_dict` for advanced specs. Examples: `examples/cookbook_constitutive_implied_ideal_gas_rho.py`, `examples/cookbook_constitutive_implied_power_law_fn.py`; tests in `tests/test_auditor.py`, `tests/test_examples_implied_cookbooks.py`.
- **π-constant scaling closure (Path A):** optional `AuditSpec` fields `invariance_pi_constant`, `invariance_compare_keys`, `invariance_scale_c` for `scaling_audit`. Second forward with built-in constant scaling so the audited group stays fixed; residual logged as `scaling/<name>/pi_constant` with R_norm scale `ε + mean(|scaled compare keys|)`. Built-in recipes for **every** registered `Groups.*` name (`moju.monitor.pi_constant_recipes`, `list_pi_constant_group_names()`); rules may use integer powers of `c` (e.g. `We`, `Gr`, `Da`).
- **Admissibility docs:** `audit()` docstring and README clarify three reporting levels (per key, per-category geometric means, overall geometric mean). PDF category section notes category scores are geometric means.
- **Examples:** `examples/cookbook_pi_constant_reynolds.py` and `examples/cookbook_pi_constant_prandtl.py` (Path A π-constant audit end-to-end); tests in `tests/test_examples_pi_constant_cookbooks.py`.
- **Models / examples:** `Models.smagorinsky_nu_t` (LES eddy viscosity template); cookbooks `cookbook_turbulence_law_of_wall.py`, `cookbook_turbulence_colebrook.py`, `cookbook_constitutive_smagorinsky.py` with `tests/test_examples_turbulence_cookbooks.py`.
- **RANS eddy viscosity (algebraic νₜ):** `Models.k_epsilon_nu_t` and `Models.k_omega_nu_t` with dissipation floors for stable AD; cookbooks `examples/cookbook_constitutive_k_epsilon.py`, `examples/cookbook_constitutive_k_omega.py` (Path B); tests in `tests/test_models.py` and `tests/test_examples_turbulence_cookbooks.py`.
- **Studio data formats:** optional extra `moju[studio-science]` for HDF5 / NetCDF / `.npy` state uploads in Moju Studio (`h5py`, `xarray`, `netCDF4`).
- **Studio π-constant gating:** π-constant scaling audits require a recomputing `state_builder` and non-empty `invariance_compare_keys`; default NPZ Path A shim is rejected when π is enabled (clear errors + tests + docs).

### Fixed

- **Path B / law FD + JAX:** detect approximately uniform 1D grid spacing and use scalar `jnp.gradient(..., h)` so float32 `linspace` and stricter JAX versions do not raise "Non-constant spacing not implemented" or skip law residuals on Python 3.9 CI. Tests use the same scalar-spacing references where `jnp.gradient(f, coord)` is unsupported.
- **Python 3.9:** avoid PEP 604 `X | Y` type hints in Studio modules so sources parse on 3.9.

### Changed

- **CI / docs:** minimal-install and `studio-science` import smoke jobs; README optional-extras table and import troubleshooting; root + Studio README updates for science extras.

## [0.4.3] - 2026-03-20

### Changed

- **PyPI metadata**: update package description wording to clarify moju as a physics-informed ML framework for enforcing governing equations and auditing physical consistency.

## [0.4.2] - 2026-03-20

### Added

- **Docs**: show how to discover valid `AuditSpec.name` ids for `Models.*` and `Groups.*` using the registry listing helpers (`list_constitutive_models()`, `list_scaling_closure_ids()`).

## [0.4.1] - 2026-03-19

### Changed

- **README**: High-conversion structure (hero, why moju, big idea, 5-minute example, what you get, use cases, core concepts, philosophy); correct moju API throughout; smoke test for 5-minute example.
- **Terminology**: "Physical Admissibility" replaced with "Physics Admissibility" in report title, docstrings, sample script, README, and CHANGELOG; sample PDF output renamed to `sample_physics_admissibility_report.pdf`.

---

## [0.4.0] - 2026-03-15

### Added

- **Scale-based R_norm**: R_norm(k) = RMS(r_k)/scale_k; scale is state-derived by default (from merged state/specs per key). Optional `r_ref` in `audit(log, r_ref=...)` overrides scale for given keys. Each log entry stores `entry["scale"]`; fallback to first-entry RMS when `scale` is missing (backward compatibility).
- **state_ref loaders**: `from_vtk`, `from_vtu`, `from_openfoam`, `from_hdf5` in `moju.monitor.state_ref`; optional extras `ref_vtk`, `ref_foam`, `ref_hdf5`, `ref_all`. Examples: `monitor_state_ref_from_vtu_demo.py`, `monitor_state_ref_from_openfoam_demo.py`, `monitor_state_ref_from_hdf5_demo.py`. Tests: `test_state_ref_meshio.py`, `test_state_ref_hdf5.py`. CI jobs for ref_vtk, ref_hdf5, ref_foam.

### Changed

- **audit()**: Uses scale_k from `r_ref` or `entry["scale"]` or fallback; R_norm(k) = RMS(r_k)/scale_k; admissibility unchanged.
- **ResidualEngine.compute_residuals**: Computes state-derived scale per key and stores in log entry.
- README and docs overview document R_norm = RMS/scale, state-derived scale, and r_ref override.
- `scripts/generate_sample_audit_pdf.py`: comment that r_norm is RMS/scale.

---

## [0.3.0] - 2026-03-09

### Removed

- **ResidualEngine** no longer accepts `models` or `key_ref`. Group/model “distance to reference scalar” residuals are removed. Use **constitutive_audit** / **scaling_audit** tied to `Models.*` / `Groups.*` with `ref_delta` and related closure options. **build_loss** is unchanged (laws only).

### Added

- **Model/Group audit registry**: audits are tied to `Models.*` and `Groups.*` functions (`ref_delta` and related). Helpers: `list_constitutive_models()`, `list_scaling_closure_ids()`.
- PDF/report categories for **constitutive** and **scaling**; disclaimer clarifies metrics are heuristic indicators, not certification.

### Changed

- **examples/slab_cooling_demo.py** updated for the new API (no engine `models`, no `key_ref`).
- README, overview (Mermaid), and landing copy describe closure-based audit.

---

## [0.2.2] - 2025-03-16

### Added

- **Custom physics hooks**: `ResidualEngine` now accepts an optional `"fn"` in law/group/model specs so users can plug in their own JAX-differentiable Models, Groups, and Laws. Specs like `{"name": "my_law", "state_map": {...}, "fn": my_residual}` use the custom callable instead of the built-in `Laws.name`, with kwargs built from `state_map`.
- **Physics Admissibility Report**: new `moju.monitor.report.write_audit_pdf` helper and `audit(..., export_dir=...)` integration to generate a Physics Admissibility Report PDF (plus optional `residuals.json` and a zipped session folder). Sample report script lives in `scripts/generate_sample_audit_pdf.py`, with output in `examples/sample_physics_admissibility_report.pdf`.

### Changed

- **Audit report wording and layout**: the report now uses the title “Physics Admissibility Report”, writes “Moju is developed by Ifimo Lab at Ifimo Analytics” in the footer (left), and the disclaimer “This report is a heuristic and not a certification.” in the footer (right).
- **Docs and GitHub Pages**: clarified terminology (Physics Admissibility), highlighted **moju.monitor** in the landing page and overview, and documented how to use custom Models, Groups, and Laws via the optional `fn` parameter.

---

## [0.2.1] - 2025-03-09

### Changed

- Single README: removed high-level architecture section from README (diagram remains in docs only) so PyPI and repo display cleanly.
- Package info: "What's included" now explicitly lists **moju.piratio** and **moju.monitor** in README and docs.
- GitHub Pages docs: light theme and readable colors (style.css, index.html); Mermaid diagram theme set to default in overview.

---

## [0.2.0] - 2025-03-08

### Added

- **`moju.monitor`** — New package for residuals, physics loss, and monitoring:
  - **ResidualEngine** — Single entry point: laws, groups, models, constants; `compute_residuals` with optional `state_ref`. *(Superseded in 0.3.0: no engine `models` or `key_ref`; use constitutive/scaling closure audits.)*
  - **build_loss** — Physics-only loss (cascaded over laws); user adds data loss in JAX or PyTorch.
  - **audit** — Computes R_norm, admissibility score, and overall admissibility score from the log; writes metrics back into the same log.
  - **visualize** — Plots RMS and metrics per key (optional matplotlib).
- Documentation: high-level architecture diagram (Mermaid) in docs; Training and monitoring (ResidualEngine) section in overview.

### Changed

- None for released APIs (0.1.x on PyPI is unchanged).

---

## [0.1.3] - Previous release

PiRatio: Groups, Models, Laws, Operators (dimensionless scaling, physical models, conservation-law residuals, differential operators). JAX-native, JIT-compiled, differentiable.
