# Strakeline cylinder pack (2.9.0)

End-to-end walkthrough on **synthetic** regular-grid cylinder fields (public
in-repo generators; no unpublished datasets). Specs are **opt-in**; with none
enabled, overall admissibility matches the prior default product.

Constitutive **implied** rows in this pack recover **governing parameters**
(such as viscosity) inferred pointwise from the field and compared with their
declared values — coefficients of the governing equations, not a turbulence or
eddy viscosity (`implied_*` APIs unchanged). Oscillator **C_m** / **C_v** are
different: they are **hydrodynamic force coefficients identified from the force
record**, not governing parameters.

Shipped pieces used here: masked **BC/IC** no-slip (faces gated in 2.8.0), wake
**conservation** (v3), **frame-acceleration** (S1), implied **C_m / C_v** (S3;
clean/steady only), **reference relations** (S4), and **force–field consistency**
(S2 / `ForceFieldSpec`, new in 2.9.0). Multi-body mask helpers and S3 realism
extensions were evaluated and **dropped**.

S2 figures: `docs/design/figures_2.9.0/item1_s2_*.png` from the Item 1 dual-set
eval. Older pack figures remain from `scripts/gen_strakeline_tutorial_figures.py`.

## 1. Synthetic cylinder field and wall mask

Potential-flow exterior around a cylinder of radius \(R\) on a uniform 2D grid,
with a frozen near-wall band \(\delta = 1.5h\) for masked no-slip.

![Flow and mask](figures/strakeline_cylinder_flow_mask.png)

```python
from moju.monitor import BoundarySpec, ResidualEngine, audit

boundary_specs = [
    BoundarySpec(
        kind="noslip",
        segment={"name": "cylinder", "mask": wall_mask},  # bool array like u
        value=0.0,
        state_key="u",
    )
]
engine = ResidualEngine(laws=[], boundary_specs=boundary_specs, constants={"hx": hx, "hy": hy})
residuals = engine.compute_residuals(state, run_mode="eval")
report = audit(engine.log, last_residual_dict=residuals)
```

## 2. Wake control-volume conservation + body-frame term

Rectangular wake CV conservation (momentum) uses the v3 dual mean∨RMS floor with
Šidák noise-only threshold. Body-frame data add an opt-in
`FrameAccelerationSpec` so the moving-frame momentum source enters the budget
and law residual.

![BC / conservation / frame](figures/strakeline_bc_cons_frame.png)

```python
from moju.monitor import ConservationSpec, FrameAccelerationSpec

conservation_specs = [
    ConservationSpec(
        quantity="momentum",
        volume={"name": "wake", "bounds_x": (i0, i1), "bounds_y": (j0, j1)},
    )
]
frame = FrameAccelerationSpec(
    a_frame=a_frame_field,  # array or callable(state)
    apply_to_conservation=True,
    apply_to_laws=True,
)
engine = ResidualEngine(
    laws=[],
    conservation_specs=conservation_specs,
    frame_acceleration=frame,
    constants={"hx": hx, "hy": hy, "ht": ht},
)
```

## 3. Force–field consistency (S2) — single cylinder and two-body pair

Exact-surface ∮(−pI+τ)·n with fluid-side interpolation (interiors blanked to NaN).
Gate path is single-grid; `E_interp` from bicubic vs fluid-quad.

![S2 detection](../design/figures_2.9.0/item1_s2_detection.png)

```python
from moju.monitor import BodySurface, ForceFieldSpec, ResidualEngine, audit

bodies = [BodySurface(name="cyl", center=(0.0, 0.0), radius=R)]
# Two-body piggyback pair: add a second BodySurface (d/D=0.25, G/D=0.1 or 0.25).
spec = ForceFieldSpec(
    bodies=bodies,
    force_ref=F_ref,           # array or callable(state)
    force_scale=0.5 * rho * U**2 * D,
    prefer_field_integration=True,  # never use state["surface_force"] on the gate path
)
engine = ResidualEngine(laws=[], force_field_specs=[spec])
report = audit(engine.log, last_residual_dict=engine.compute_residuals(state, run_mode="eval"))
row = report["force_field_reports"][0]
```

On the registered two-body manufactured fixture, clean relative mismatch is
≈ **0.009** (near ε_F = 10⁻²) — still unflagged, but thin-gap geometry is the
hard case. Results: [`docs/design/2.9.0-item1-results.md`](../design/2.9.0-item1-results.md).

## 4. Implied \(C_m\), \(C_v\) from motion and force (S3)

Use on **clean, steady** signals only (see Limitations).

```python
from moju.monitor import OscillatorSpec

spec = OscillatorSpec(y=y, F_fluid=F, rho=rho, D=D, U=U, dt=dt)
engine = ResidualEngine(laws=[], oscillator_specs=[spec])
report = audit(engine.log, last_residual_dict=engine.compute_residuals(state, run_mode="eval"))
row = report["oscillator_reports"][0]  # C_m, C_v, half-widths, identifiable
```

![Oscillator Cm Cv](figures/strakeline_oscillator_cm_cv.png)

## 5. Reference relations (S4): St–Re and Cd bands

```python
from moju.monitor.reference_registry import check_reference

st = check_reference("cylinder_st_re_v1", {"Re": 100.0, "St": 0.167})
cd = check_reference("cylinder_cd_re_v1", {"Re": 100.0, "Cd": 1.20})
# status: in_band | out_of_band | outside_validity_range
```

![St Cd](figures/strakeline_reference_st_cd.png)

## 6. Calibrated implied verdicts (experimental)

**Experimental** as of the 2.9.0 every-cell re-score. Defaults remain legacy:

For constitutive patches on governing parameters inferred pointwise from field
data (not turbulence viscosity), enable the opt-in calibrated path:

```python
engine = ResidualEngine(
    laws=[...],
    constants={..., "implied_conformal_scale": s},  # calibrate on your family
    implied_error_estimates=True,
    implied_identifiability="calibrated_patch",
)
```

See [`calibrated-patch-verdicts.md`](calibrated-patch-verdicts.md). Exchangeability
of calibration and evaluation patches is required for coverage claims.

## Limitations

- **S1 noisy law residual:** on registered noisy twins
  (\(\sigma\in\{10^{-4},10^{-3}\}\), white and pink), law detection reaches rate
  ≥ 0.95 only at **5×** the residual amplitude scale (not at 3×). Clean-data S1A
  still clears ≥0.95 at ≥3×.
- **S3:** use on clean, steady, single-mode signals. A 2.9.0 realism attempt
  **DROP**ped (harmonic C_v coverage fails; ~28% error with startup transients).
- **Masked curved-wall no-slip** was **not** validated on noisy data in 2.8.0
  BC/IC gates (domain faces only). In 2.9.0 the noisy FAR on a cylinder mask was
  **0.033–0.040**; multi-body mask helpers were **DROP**ped.
- **S2 thin-gap / two-body:** clean manufactured mismatch ≈ **0.009** (near ε_F);
  interiors must be blanked (NaN) — smooth-through-wall fields are not a valid path.
- **calibrated_patch** is **experimental** (every-cell 1D re-score fails; default
  remains `"legacy"`).
- **2D and regular grids only** for the cylinder mask / wake CV examples here.
- **Geometric interpolation error** near curved walls on a regular grid remains:
  the \(\delta=1.5h\) mask band is a discrete surrogate for the true surface.
