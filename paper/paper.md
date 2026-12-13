---
title: 'Moju: Physics admissibility auditing for scientific machine learning surrogates and simulation fields'
tags:
  - Python
  - scientific machine learning
  - verification and validation
  - physics-informed learning
  - computational fluid dynamics
authors:
  - name: Abiodun Olaoye
    orcid: '[ORCID]'
    affiliation: "1"
affiliations:
  - name: Ifimo Lab (Ifimo Global Solutions LLC)
    index: 1
date: 12 December 2026
bibliography: paper.bib
---

# Summary

Moju is an open-source Python library that audits predicted or simulated fields against user-stated governing laws and constitutive relations. Given collocated state arrays, Moju evaluates residual norms, optional implied-parameter closures with identifiability checks, and opt-in side audits (for example boundary/initial conditions, integral conservation, and fluid–structure interface energy). Results are reported as admissibility scores and qualitative tiers with coverage and provenance metadata. The core stack is JAX-native, with a PyTorch-facing surface and optional adapters for common SciML ecosystems. Moju does not invent physics: it measures consistency with the laws and closures the user supplies.

# Statement of need

Scientific machine learning surrogates and high-fidelity solvers both produce dense field data. Practitioners need a reproducible way to ask whether those fields satisfy the PDEs and constitutive assumptions they claim to obey, including where checks are not informative. Existing training losses and one-off residual scripts rarely standardise scoring, identifiability, or audit packaging across JAX and PyTorch workflows. Moju addresses that gap as a library API and CLI/MCP surface for admissibility auditing of surrogates and solver snapshots, with versioned report schemas and optional extras for I/O, training callbacks, and adapters.

# State of the field

Physics-informed learning commonly embeds PDE residuals in training objectives [@raissi2019physics]. Separate verification tools inspect trained simulators: PDECheck evaluates time-stepping consistency, conservation, perturbation response, and declared scaling laws for learned simulators [@pdecheck2026]. Broader SciML stacks (PINN frameworks, neural operators, PhysicsNeMo) focus on model construction rather than post-hoc admissibility reports. Moju is complementary: it audits fields you already have—surrogate outputs or classical CFD/FEM snapshots—via residual and implication-based checks with identifiability gating, rather than replacing a training framework or claiming rollout superiority over other verifiers. A short comparison appears in the project documentation (`docs/related-tools.md`).

# Software design

Moju separates **governing-law residuals** from **constitutive / implied** checks. Users assemble a `ResidualEngine` with law specs (built-in `Laws.*` names or `register_law` callables), optional dimensionless groups, and constitutive audits. Default training-mode evaluation scores laws and constitutive categories; eval mode can add reference comparisons. Admissibility tiers derive from scores in `[0, 1]` with documented cutoffs. Law-linked implied audits recover parameters (for example implied viscosity) when inputs support them, and mark points **not identifiable** when conditioning fails. Opt-in side specifications attach boundary/IC, conservation, frame, force–field, oscillator, and interface-energy reports without changing defaults when unused. Optional extras isolate heavy or environment-specific dependencies (`torch`, `neuraloperator`, empty `physicsnemo` adapter extra, `mcp`, and others). Report schema versioning and a CLI/`moju-mcp` entry point support agent and CI consumption.

Operationally, Path A–style paper notebooks exercise training-time residual engines under pinned dependencies, while Path B–style workflows audit exported fields without retraining. Coverage metadata records masked, non-finite, and not-identifiable points so a high score cannot hide empty or uninformative regions. Packaging follows standard Python tooling (`pyproject.toml` extras, MIT license, CITATION.CFF), with a documented release process aimed at reproducible wheels and provenance attestations on PyPI. Tutorials and adapter guides describe when each optional extra is appropriate so install footprints stay intentional.

# Research impact statement

Public artefacts supporting Moju’s research utility include: the Zenodo preprint and record DOI [10.5281/zenodo.20519331](https://doi.org/10.5281/zenodo.20519331) [@moju_zenodo]; three documented reproducible case studies in the repository—Nektar++ cylinder flow at Reynolds number 100 with converged forces vs near-wall physics, PINN slab cooling with paper-parity notebooks, and Burgers FNO fields compared to certified viscosity bounds; a tagged open-source release history on PyPI/GitHub; an automated test suite and paper-golden / Path A regression gates used in release preparation; and Colab-linked reproduction notebooks under `examples/Notebooks/`. Forthcoming archival publication: [PAPER 1 CITATION].

# AI usage disclosure

AI coding agents assisted with implementation, tests, and documentation for Moju releases. Correctness was not accepted from generation alone. Release work used **pre-registered gates** (criteria and seeds recorded before evaluating outcomes), **run ledgers** documenting every evaluation attempt, **provenance records** for decisions that needed re-checks on committed SHAs, explicit **DROP** of features that failed honest gates, and **regression / paper-parity** suites (paper goldens, default parity, Path A constitutive fingerprint, Burgers case-study metrics) on release-candidate commits. Maintainers remain responsible for review and for Developer Certificate of Origin sign-off on contributions. Tooling used in assisted sessions: [AI TOOLS AND VERSIONS].

# Acknowledgements

Ifimo Lab (Ifimo Global Solutions LLC) supports Moju development. Community contributions via GitHub issues and pull requests are welcome under the project Code of Conduct.

# References
