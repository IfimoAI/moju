# Law-linked implied audits

When you select a governing law in `ResidualEngine` or `MonitorConfig`, Moju can **automatically** add matching **constitutive** audit rows for supported laws. Each row uses the standard **`implied_delta`** closure.

## Residual fed to `R_eff` (model-normalised fractional residual)

Let \(F\) be the catalog model output (`Models.*` from state) and \(\tilde F\) an alternate value from **`implied_value_key`** or **`implied_fn`**. The per-point fractional residual fed into logging and audit is

\[
\delta = \frac{F - \tilde F}{|F| + \varepsilon}, \qquad \varepsilon = 10^{-30}.
\]

It is element-wise, so scalar, vector and tensor predictions are all supported (the formula broadcasts over every component). The same array is what the constitutive **divergence** plot displays and what the **consistency** plot uses for its percentage bands — so what you see is what the engine scores. `closure_debug["delta"]` stores `δ`; `closure_debug["raw"]` keeps the dimensional difference `F − ˜F` for diagnostics.

## `implied_fn` flavours

Two `implied_fn` styles cover all supported laws:

1. **Scalar-coefficient safe-division.** The law rearranges to solve for a single material property (e.g. Fourier: \(\alpha = T_t / T_{\text{laplacian}}\); Fick: \(D = \phi_t / \phi_{\text{laplacian}}\); wave: \(c = \sqrt{\phi_{tt}/\phi_{\text{laplacian}}}\)). The helper uses `_safe_ratio` to NaN-mask ill-conditioned regions, so points where the denominator vanishes appear as `NaN` rather than huge finite values; downstream reductions are nan-aware.
2. **Approximate / direct-field reconstruction.** The constitutive term is vector or tensor valued and cannot be inverted to a single scalar coefficient by safe division. The helper returns the law-implied vector/tensor field directly so the engine can compute element-wise `F − ˜F`. Covers stress (Hooke's law), density (mass compressible), turbulent viscous acceleration (compressible / incompressible momentum balance), and μ rows (NS / Stokes) / Burgers **ν**, which use `_project_scalar_coefficient` (a least-squares projection onto `u_laplacian`) to recover a per-point scalar from a vector balance.

Both flavours feed into the same fractional residual `δ = (F − ˜F) / (|F| + ε)`, producing an array of the same shape as `F`. **`Models.*`** still uses your physical state keys; the monitor residual is always model-normalised as above.

This answers: *“Does the constitutive closure in the catalog agree with what the PDE fields imply locally?”* without requiring **`state_ref`**. It is **not** a claim that the closure matches experiment—only that it matches the **same predicted state** you pass to the law.

These implied residual keys are **pointwise closure / cheat-detector** checks: admissibility uses **worst-point** `max |δ|` (logged as **`r_max`**), not RMS, so a single bad collocation point cannot hide behind average compliance. Logged **`rms`** remains RMS for training plots and loss. Category rollup for constitutive closure keys uses **minimum** admissibility.

### How `visualize()` renders constitutive results

When `visualize()` is called after training or eval, the constitutive row of the monitor dashboard shows two sub-panels:

- **Constitutive Divergence** (heatmap or line): the normalised delta `δ = (pred − implied) / (|pred| + ε)` across all spatial collocation points — the **same array** that feeds logged **`rms`** (RMS) and audit **`r_max`** (worst-point). The colour scale is diverging and centred on zero; values near zero indicate the model is consistent with the law-implied term at that location.
- **Constitutive Consistency** (line plot): the model (`pred`) and law-implied (`implied`) constitutive values as separate lines for the worst-divergence time slice (transient data) and the worst-divergence y/z row (2D/3D). Slice selection defaults to **max |δ|** (audit-aligned with **`r_max`**), falling back to **mean |δ|** when the max slice is mostly NaN or driven by a lone collocation spike; the title/subtitle note mean fallback when it occurs. The selected `t` value is shown in the title (e.g. `worst t ≈ 12.34`). Steady-state 1-D data shows all spatial points without any row selection. Spatially varying acceptability bands centred on the model curve show **±0.1 %** (green), **±0.1–0.5 %** (amber), and **±0.5–1 %** (red) tolerance zones based on the local model magnitude; these align with admissibility tier cutoffs at default `scale_k = 1e-2`. The y-axis spans at least **±1.5 %** around the model for band context and expands when implied values exceed that window. Faint dotted tier boundary lines at **±0.1 %**, **±0.5 %**, and **±1 %** carry hover labels (`+0.1% Δ`, `−0.5% Δ`, etc.).

In the README's minimal 1D slab-cooling example, the user supplies a Path B `state_pred`
with `T`, `T_t`, `T_laplacian`, coordinates, and material properties. Because those
derivative keys are already present, no finite-difference inference is needed. Selecting
`fourier_conduction` through `build_minimal_residual_engine(...)` is enough for Moju to
prepend the `thermal_diffusivity/law_fourier_conduction` implied audit.

**Training vs eval:** **`implied_delta`** law-linked rows run in both **`run_mode="training"`** (default) and **`run_mode="eval"`**. **`ref_delta`** on those rows (and separate **`data/`** pred−ref) runs only when you call **`compute_residuals(..., run_mode="eval", state_ref=...)`**. See [monitor_training_vs_eval.md](monitor_training_vs_eval.md).

Implied constitutive δ (especially Burgers **ν**) is sensitive to Laplacian quality. On Path B, prefer spectral or model-native spatial derivatives over coarse FD when those audits lead the study — see [path_b_derivatives.md](path_b_derivatives.md).

## Configuration

| Mechanism | Behavior |
|-----------|----------|
| `MonitorConfig(law_implied_audits=True)` (default) | Prepend law-linked rows before your `constitutive_audit`. |
| `ResidualEngine(..., law_implied_audits=False)` | Skip prepending (dict-only construction). |
| Expert JSON / `merge_simple_config_with_json_override` | Optional `"law_implied_audits": false` to disable. |

Rows are merged in **`merge_law_implied_audit_specs(laws_spec, enabled=...)`**. Inspect coverage with **`list_laws_with_implied_diagnostics()`** and intentional best-effort gaps with **`law_implied_unsupported_reasons()`**.

## Auto materialization (`derived_state_chain`)

Law-linked rows only define **which** constitutive audits exist and how **`implied_fn`** recovers the law-implied term. Dimensionless **groups** may still need the same quantity as a **state key** (e.g. **`alpha`** for **`Groups.fo`**).

When a constitutive audit’s **`name`** is registered in **`moju.monitor.model_derived_registry.MODEL_DERIVED_REGISTRY`** and its **`output_key`** appears in some **`groups`** **`state_map` value**, :class:`ResidualEngine` **appends** a matching JSON DSL step to **`derived_state_chain`** at engine construction (same rules as Moju Studio’s **`enrich_fragment_from_model_audits`**). Supported catalog bridges today: **`thermal_diffusivity`** (\(\alpha = k/(\rho c_p)\)), **`mass_diffusivity`** (\(D = \mathrm{Fo}_{\text{mass}}\,L^2/t\)), **`wave_speed_from_st`** (\(c = \omega L/\mathrm{St}\)).

**`user_fns`:** Before **`apply_derived_state_chain`**, the engine runs **`user_fns`** for any **reference keys** used in those expressions (e.g. materialize **`k`** from **`T`** via **`user_fns['k']`**) so nonlinear conductivities work without duplicating **`alpha`** in the NPZ.

**`pred` for implied audits** remains **only** the catalog **`Models.*`** evaluation on the audit’s **`state_map`**; auto materialization does not substitute a different **`pred`**.

## Residual keys and `ref_delta`

Each auto row sets **`residual_basename`** so keys stay unique when multiple laws or manual audits use the same `Models.*` / `Groups.*` name:

- Example: `constitutive/thermal_diffusivity/law_fourier_conduction/implied_delta`

If **`state_ref`** is passed and **`run_mode="eval"`**, **`ref_delta`** is computed for the same row **unless** the spec sets **`include_ref_delta: false`**. With **`run_mode="training"`**, **`state_ref`** is ignored for **`ref_delta`** (use an eval pass after training). `ref_delta` keeps its symmetric / reference normalisation (`raw / (ε + |F(pred)| + |F(ref)|)`, or `raw / (ε + |ref|)` when **`ref_delta_ref_key`** / **`{output_key}_ref`** resolves).

## Constitutive-only policy

Moju uses strict constitutive semantics for law-linked implied rows:

- law-linked implied rows are `category: "constitutive"` only;
- group/scaling implied rows are not auto-added;
- scaling-linked laws are mapped through constitutive target models (e.g. viscosity, diffusivity, wave speed) when available.

For **Fourier conduction**, Fo and α are linked by **α = Fo·L²/t** for fixed **t**, **L**. To avoid double-counting and keep constitutive semantics, the registry adds only **`thermal_diffusivity`** implied residual.

## Covered laws (registry)

The mapping lives in **`moju/monitor/law_implied_diagnostics.py`** (`_LAW_IMPLIED_ROWS`). At a glance:

| Law | Auto implied constitutive audit | Notes |
|-----|-------------------------------|-------|
| `fourier_conduction` | `thermal_diffusivity` | Implied \(\alpha = T_t / T_{\text{laplacian}}\); model uses **k**, **rho**, **cp**. |
| `fick_diffusion` | `mass_diffusivity` | Implied \(D = \phi_t / \phi_{\text{laplacian}}\); model uses **fo_mass**, **t**, **L**. |
| `wave_equation` | `wave_speed_from_st` | Implied \(c = \sqrt{\phi_{tt}/\phi_{\text{laplacian}}}\); negative or ill-conditioned ratios become **NaN**. |
| `advection_diffusion` | `scalar_diffusivity_from_pe` | Implied \(\kappa = (\phi_t + \mathbf u\!\cdot\!\nabla\phi)|\mathbf u|L / \phi_{\text{laplacian}}\). |
| `momentum_navier_stokes` | `dynamic_viscosity_from_re` | Implied **μ** from LSQ \(\tilde\nu^* = \mathrm{argmin}\|(u_t+(u\cdot\nabla)u+\nabla p-f)-\nu^*\nabla^2u\|\), then \(\tilde\mu=\rho U L\,\tilde\nu^*\) with **declared** reference \(U,L\) (never local \(\|u\|\)). Conditioning gate masks weak points; see below. |
| `stokes_flow` | `dynamic_viscosity_from_re` | Implied **μ** from LSQ of \(\nabla p\) onto \(\nabla^2u\), same \(\rho U L\) conversion and gate. |
| `burgers_equation` | `kinematic_viscosity_from_re` | Implied **ν** from LSQ of \(u_t + u\cdot\nabla u\) onto \(\nabla^2u\) (1D/2D/3D). Catalog \(\nu = U L/\mathrm{Re}\). Same conditioning gate; reported \(\widetilde{\mathrm{Re}}=U L/\tilde\nu\). |
| `momentum_incompressible_newtonian_laplacian` | `turbulent_viscous_acceleration_*` | Three auto rows: k-ω, k-ε, and Smagorinsky; **subtract** mode **`pred − implied_fn`**. |
| `momentum_compressible_newtonian_laplacian` | `turbulent_viscous_acceleration_compressible_*` | Three auto rows: compressible k-ω, k-ε, and Smagorinsky; **subtract** mode. |

## Unsupported laws (best effort)

Laws without an entry add **no** law-linked implied rows. These gaps are intentional and documented in **`law_implied_unsupported_reasons()`** (same module). Typical reasons include:

- no single constitutive/scaling target to rearrange (`mass_incompressible`, `mass_compressible`),
- geometry/material specific inversion not encoded as one catalog closure (`laplace_beltrami`, `hookes_law_residual`),
- model-context-dependent closure choice (`darcy_flow`, `brinkman_extension`),
- laws requiring domain-specific closure/model choices not yet encoded in the constitutive registry.

If you still want implied constitutive checks for unsupported laws, add explicit rows under `constitutive_audit` with a custom `implied_fn`. The residual will be normalised as `(F(pred) − implied) / (|F(pred)| + ε)`.

## Studio and dependency planning

**`build_studio_auto_fragment`** prepends the same dict rows (with **`implied_fn`** attached) and sets **`law_implied_audits: true`**.

**`apps/moju_studio/studio_dependency_planner`** uses **`effective_audit_specs_for_fragment(fragment)`** so required keys (e.g. **k**, **rho**, **cp** for Fourier) appear in preflight even though JSON exports omit callables.

## User functions for constitutive terms (Python-only)

If a law-linked implied constitutive row requires inputs like **`k`**, **`rho`**, or **`mu`**, you can supply them either as arrays/scalars in `state_pred` / `constants`, **or** as Python callables keyed by the **output state key** via `ResidualEngine(user_fns=...)`.

For **Burgers**, the law-linked row is **`kinematic_viscosity_from_re`** with **`output_key="nu"`**. Catalog **ν** needs **`U`**, **`L`**, and **`re`** (resolved through the law `state_map`, e.g. `"re": "Re"`). The implied side is recovered from the velocity fields alone via last-axis projection; you do **not** need **`mu`** or local **`|u|`** for that audit.

For **Navier–Stokes / Stokes** implied **μ**, the catalog model is
\(\mu=\rho U L/\mathrm{Re}\) with the same declared **`U`**, **`L`**, **`rho`**, **`re`**.
Do **not** pass the velocity field as the Reynolds velocity argument.

### Conditioning gate (viscosity rows)

Implied viscosity is scored only where the viscous contribution is identifiable.
Both checks are required (defaults **0.1**):

1. **Term fraction** — \(|\beta\nabla^2\mathbf u| / \max_i |\mathrm{term}_i| \ge\) `implied_term_fraction`, where \(\mathrm{term}_i\) runs over \(u_t\), advection, \(\nabla p\), optional body force, and the viscous term itself.
2. **Fit quality** — \(|\beta\nabla^2\mathbf u| / (|\beta\nabla^2\mathbf u| + |\mathrm{rhs}-\beta\nabla^2\mathbf u|) \ge\) `implied_fit_quality_fraction` (defaults to the same value as `implied_term_fraction` when unset).

Configure via constants: `implied_term_fraction`, `implied_fit_quality_fraction`, `implied_min_identifiable_fraction` (default 0.05), `implied_min_identifiable_count` (default 8). Excluded points are NaN in \(\delta\); `closure_debug` reports `term_fraction`, `fit_quality`, `excluded_fraction`, `mu_tilde_global` / `nu_tilde_global`, and `re_tilde_global`. If too few points remain, admissibility for that key is **Not identifiable** (see `log[-1]["implied_identifiability"]` and `audit(... )["implied_identifiability"]`).

**“Not identifiable” means the constitutive check could not be evaluated** (too few gated points) — **not** that it passed. The row is shown explicitly with excluded fraction and reason in the Python report object, JSON export, PDF report, and Plotly dashboard / worst-keys listing; it is only omitted from the category/overall rollup so it does not force Non-Admissible.

**When are implied properties identifiable?** Prefer regions where the constitutive term is not dwarfed by the rest of the balance (e.g. viscous-dominated Stokes/low-Re patches). Inertia-dominated high-Re patches may be excluded even when the PDE residual is small — that is intentional, not a law failure. Safe-division rows (Fourier \(\alpha\), Fick \(D\), …) already NaN-mask vanishing denominators; viscosity rows use the gate above.

### Calibrated patch path and conformal scale `s` (experimental)

Opt-in `ResidualEngine(..., implied_identifiability="calibrated_patch")` replaces the
legacy term-fraction gate with uniform patches, noise-aware half-width `Y`, and a
conformal scale `s` (see `moju.monitor.implied_calibrated_patch` and
`docs/tutorials/calibrated-patch-verdicts.md`).

**Obtaining `s` without ground truth.** Coverage of \(\tilde\nu \pm s Y\) requires
exchangeability with a calibration family. Moju does **not** ship a defensible
cross-family default `s`. If `constants["implied_conformal_scale"]` is omitted, the
engine uses **`s = 1`**. Prefer calibrating on your own family via
`conformal_scale(...)` and passing the learned value. The 2.7.0 go/no-go for this
path **dropped**; treat the API as experimental.

### Region-aware fitting and scoring (Moju 2.3)

Optional named **regions** let you fit implied parameters (e.g. ν̃) and score every
audited law **inside** user-defined subsets of the domain. With ``regions=None``,
behaviour is bit-identical to 2.2.0.

**What per-region fitting tells you.** A global LSQ ν̃ is a single blend across the
whole field. Per-region fits recover local material values when the physics is
piecewise (different viscosity bands) or when only part of the domain is
identifiable. Per-region scores show where constitutive or residual failure is
localized — a small noisy band can drop one region's score while others stay High,
even when a global p95 metric still looks fine.

**Why derivatives stay global.** Finite-difference / spectral / autodiff operators
need the full stencil neighbourhood. Cutting the mesh before differentiating would
corrupt boundary-adjacent points inside a region. Moju always differentiates (or
accepts supplied derivatives) on the full field; region masks only select which
points enter LSQ fits and score reductions (via 0/1 weights).

**Identifiability per region.** The same term-fraction / fit-quality gate as 2.1+
runs inside each region. A region can be ``Not identifiable`` while another is
``ok``. Separately, if a region has fewer than ``region_min_points`` (default
**16**), it is reported as ``Insufficient points`` rather than scored. That
default is a **fit minimum** only (at least twice ``implied_min_identifiable_count``
= 8, and matching the spatial-safeguard absolute floor). It is **not** a
percentile-adequacy threshold and is not tuned to any dataset.

**Percentile adequacy (when ``implied_metric="percentile"``).** For each region
and for the global audit, Moju reports the expected excluded-tail count
``n_points × (1 − p/100)`` with status:

- ``equivalent_to_worst_point`` if ``tail < 1`` (p95 needs ``n ≥ 20`` to exclude
  any point);
- ``low_tail_count`` if ``1 ≤ tail < 5``;
- ``ok`` otherwise (``n ≥ 100`` recommended for p95 so ``tail ≥ 5``).

These flags appear in ``region_results`` and JSON export; they do not change scores.

**Moju does not aggregate regions into a verdict.** There is no min/mean over
regions and no automatic gate. The global audit score is exactly the 2.2 result.
Region tables are additional reporting; you decide how to use them.

**Generic example** (near-boundary band vs interior):

```python
import numpy as np
from moju.monitor import ResidualEngine

# Distance from a wall at x=0; band = near wall, core = interior
x = state["x"]  # shape (nx, ny) or broadcastable
dist = np.asarray(x)  # already distance from x=0 if wall is at 0
band = dist < 0.1
core = dist >= 0.1

engine = ResidualEngine(
    laws=[...],
    constants={"rho": 1.0, "U": 1.0, "L": 1.0},
    regions={"near_wall": band, "interior": core},
    region_min_points=16,  # default
)
engine.compute_residuals(state, weighted_norms=False)
report = audit(engine.log)
# report["region_results"]["regions"]["near_wall"]["per_key"][...]
# report overall / per_key global scores unchanged vs regions=None
```

See [`MIGRATION_2.2_to_2.3.md`](MIGRATION_2.2_to_2.3.md).

### Opt-in robust scoring (Moju 2.2)

Defaults match 2.1: ``implied_metric="worst_point"``, ``implied_noise_normalization=False``.
Governing-law scoring is never changed. See [`MIGRATION_2.1_to_2.2.md`](MIGRATION_2.1_to_2.2.md)
for the full formula, per-call API, and precedence (per-call kwarg > constructor kwarg >
`constants` > default).

| Option | Default | Use when |
|--------|---------|----------|
| `implied_metric` | `"worst_point"` | Set `"percentile"` if a few spikes dominate `max ‖δ‖` |
| `implied_percentile` | `95` | With percentile metric |
| `implied_noise_normalization` | `False` | See [when to prefer noise normalization](#when-to-prefer-noise-normalization) |

Reports always keep raw ``max ‖δ‖`` as ``r_max_raw`` and record which metric/normalization
produced ``score_for_admissibility``. Every ``audit`` / ``evaluate`` result also carries
``implied_scoring_settings`` (metric, percentile, noise flag, Moju version). **Default and
opt-in scores/tiers are not directly comparable** — cite the settings with any number you
publish.

#### When to prefer noise normalization

**What it corrects.** Raw fractional δ compares ``F − implied`` to ``|F|`` alone. When the
local balance residual is already large relative to the constitutive term, that deviation is
partly explained by residual/derivative noise rather than a systematic property mismatch.
Noise normalization softens δ by adding a per-point noise level
``ε = |r_balance| / (|basis| + ε_m)`` in the denominator, so
``δ_nn = (F − implied) / (|F| + ε + ε_norm)``. When ``|F − implied| ≈ ε``, ``|δ_nn|`` drops
relative to raw ``|δ|``; when ``ε → 0``, ``δ_nn`` recovers the 2.1 fractional δ.

**When it can change a verdict.** Sparse spikes or Path B FD noise near boundaries can push
``max |δ|`` across a tier cut while most of the field is fine. Combining
``implied_noise_normalization=True`` with ``implied_metric="percentile"`` often keeps High
or Moderate when the default worst-point path drops a tier on those spikes — without
changing governing-law scores.

**When not to use it.** Do **not** enable it to “pass” a genuine constitutive mismatch (half-
domain wrong viscosity, wrong catalog α, etc.): those cases stay Low / Non-Admissible under
opt-in. Prefer defaults for paper reproduction and for comparing runs bit-identically to 2.1.
Noise normalization is also unnecessary when derivatives are exact (analytic Path A) and
``max |δ|`` already reflects a clean field.

**Small generic example** (1-D Fourier-style ratio residual):

```python
# F = 1, raw deviation = F − implied
# At a quiet point: raw=0.01 → δ≈0.01, δ_nn≈0.01/1.01 (almost unchanged)
# At a noisy point: raw=1.0  → δ≈1.0,  δ_nn≈1.0/2.0 = 0.5 (softened)
from moju.monitor.implied_scoring import noise_normalized_delta
import jax.numpy as jnp
F = jnp.array([1.0, 1.0])
raw = jnp.array([0.01, 1.0])
d_nn = noise_normalized_delta(pred=F, implied=F - raw, raw=raw, debug={})
```

Example: let Moju materialize `k`, `rho`, and `alpha` from `T` (so the Fourier implied `thermal_diffusivity` check can run without you precomputing those fields):

```python
engine = ResidualEngine(
    constants={"cp": 900.0},
    laws=[{"name": "fourier_conduction", "state_map": {"T_t": "T_t", "T_laplacian": "T_xx", "fo": "fo", "t": "t", "L": "L"}}],
    groups=[{"name": "fo", "output_key": "fo", "state_map": {"alpha": "alpha", "t": "t", "L": "L"}}],
    user_fns={
        "k": lambda T: 200.0 * (1.0 + 0.001 * (T - 400.0)),
        "rho": lambda T: 2700.0 * (1.0 - 0.0001 * (T - 400.0)),
        "alpha": lambda k, rho, cp: k / (rho * cp),
    },
)
```

Notes:
- `user_fns` are **Python-only** (not JSON-serializable); Studio config previews remain conservative and will still list the raw keys (e.g. `k`, `rho`) as required unless you provide them in NPZ/constants.

## Custom extensions

Expert users can attach **`implied_fn`** on manual **`constitutive_audit`** dict rows (same model-normalised fractional shape as law-linked rows). Use **`residual_basename`** for unique log keys when reusing a `Models.*` name. Balance-style diagnostics (`implied_balance_fn`) are no longer supported; express them as an `implied_fn` returning the implied side directly so the engine can compute `(F − implied) / (|F| + ε)` element-wise.
