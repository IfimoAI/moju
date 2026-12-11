# Interface energy balance (`InterfaceEnergySpec`)

Opt-in Layer-2 check that the work done by the fluid force on a scalar structural
DOF matches the change in structural energy (kinetic + potential + damping
dissipation) over a time window.

## Physical force

`F_fluid` must be the **physical** fluid force on the structure. Do **not**
include an artificial added-mass term \(m_a\ddot y^*\) from loosely coupled FSI
schemes. Pass the force without that term; including it will generally **Flag**
a case that would otherwise **Pass**.

## Scale

The **default** `scale="structural"` normalizes by structural mechanical power
reconstructed from \((y,m,c,k)\). A contaminated force therefore cannot inflate
the denominator and hide the imbalance.

`scale="registered"` uses \(\mathrm{RMS}(|F\dot y|)\cdot|W|\) as in the original
plan formula. **Warning:** if `F_fluid` wrongly includes artificial added mass,
that option can inflate \(E_{\mathrm{scale}}\) and **mask** the error.

## Usage

```python
from moju.monitor import InterfaceEnergySpec, ResidualEngine, audit

spec = InterfaceEnergySpec(
    y=y, F_fluid=F_physical, m=m, c=c, k=k, dt=dt,
    # scale="structural" is the default
)
eng = ResidualEngine(laws=[], interface_energy_specs=[spec])
res = eng.compute_residuals({"y": y, "F": F_physical, "ht": dt}, run_mode="eval")
report = audit(eng.log, last_residual_dict=res)["interface_energy_reports"][0]
```

Gate results: `docs/design/2.10.0-item7-results.md`.
