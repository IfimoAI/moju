# Versioning policy

moju follows [Semantic Versioning](https://semver.org/) (semver) with one clarification for the 0.x line.

## Version format

**MAJOR.MINOR.PATCH** (e.g. 0.1.3)

- **PATCH** (0.1.x → 0.1.4): Bug fixes and backward-compatible changes only. No API breakage.
- **MINOR** (0.1 → 0.2): New features, optional parameters, or new APIs. Existing public APIs remain supported; breaking changes are avoided but may occur with a deprecation period.
- **MAJOR** (0.x → 1.0, or 1.x → 2.0): Breaking changes allowed. Public APIs may be removed or changed; we document migrations in release notes.

## 0.x vs 1.0 vs 2.0

- **0.x:** The library is still evolving. We keep patch releases (0.1.x) backward compatible. Minor releases (0.2, 0.3) may introduce breaking changes after deprecation where feasible.
- **1.0 and later:** Breaking changes are a major bump. 1.x minor and patch releases stay backward compatible.
- **2.0:** Scoring defaults change (Path B `fd_order=4`, weighted norms with a percentile safeguard). Tier *cutoffs* are unchanged. Reproduce 1.x with `fd_order="legacy"` / `weighted_norms=False`, or `moju<2`. See [`docs/MIGRATION_1x_to_2.0.md`](docs/MIGRATION_1x_to_2.0.md).
- **2.1:** Law-linked implied viscosity (laminar NS/Stokes/Burgers governing ν/μ inferred pointwise vs declared) uses momentum LSQ and declared reference ``U`` (not local ``|u|``). See [`docs/MIGRATION_2.0_to_2.1.md`](docs/MIGRATION_2.0_to_2.1.md).
- **2.2:** Opt-in robust scoring for implied constitutive rows (percentile / noise normalization). Defaults unchanged from 2.1. See [`docs/MIGRATION_2.1_to_2.2.md`](docs/MIGRATION_2.1_to_2.2.md).
- **2.3:** Optional named regions for per-region constitutive (implied) fits and per-law scores. Global audit with ``regions=None`` is bit-identical to 2.2. See [`docs/MIGRATION_2.2_to_2.3.md`](docs/MIGRATION_2.2_to_2.3.md).
- **2.10.2:** Docs-only clarification of implied / governing-parameter terminology; no API or behaviour change.
- **2.10.3:** Docs-only: constitutive audits as pointwise inference; laminar vs turbulence-closure wording scoped.
- **2.5:** Opt-in ``boundary_closure="order_elevated"`` for coarse/moderate grids. Default ``"matching"`` unchanged. Dense-grid float64 FD pointwise misses are roundoff-limited (issue #46).

## Releases

Each release is tagged `vX.Y.Z` and published to PyPI. Build, upload, and tag steps are in [`docs/PUBLISHING.md`](docs/PUBLISHING.md).

## Deprecation

Before removing or changing a public API we will:

1. Mark it deprecated (docstring and/or `warnings.warn`) in a release.
2. Remove or change it in a later **major** (or minor, for 0.x) release, with a note in the changelog.

## Summary

| Release type | Backward compatible? |
|--------------|----------------------|
| Patch (x.y.**z**) | Yes |
| Minor (x.**y**.0) | Yes on 1.x; 0.x may break after deprecation |
| Major (**x**.0.0) | No; breaking changes expected |
