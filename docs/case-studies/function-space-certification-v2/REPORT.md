# Moju vs formal certification on a Burgers neural operator

Neural operators are fast, but are their outputs physically right? Hsiang, George and Anandkumar ([*Function-Space Certification for Neural Operators*, 2026](https://arxiv.org/abs/2611.09038)) answer this with rigorous interval bounds. Moju takes a lighter route: it reads a trained model's output and recovers **governing parameters** (such as viscosity) **inferred pointwise from the field and compared with their declared values**. That implied viscosity is a coefficient of the **laminar** 1D Burgers equation, not a turbulence or eddy viscosity. API names such as `implied_*` are unchanged.

We compared the two on the authors' published 1D Burgers Fourier neural operator.

## Setup

- **Model:** the authors' published 1D Burgers FNO ([code](https://github.com/neuraloperator/function-space-certification-no)), declared viscosity ν = 0.01 (laminar viscous Burgers).
- **Moju** (`pip install moju==2.5.0`): implied viscosity ν̃ = (u_t + u·u_x) / u_xx from the model's output (governing ν inferred pointwise vs declared), with Moju's identifiability check marking where the estimate is reliable.
- **Certified reference:** the same quantity computed by interval arithmetic on the authors' certified derivative bounds; we compare against the midpoint.
- **Grid:** 1024 × 256 (space × time).

## Results

**Moju matches the certified values.** On 7,760 sampled points where Moju's estimate is reliable, the typical relative difference is 5 × 10⁻⁵, and 99.9% of points agree within 10%.

![Governing viscosity (implied ν): Moju vs certified](figures/burgers_implied_nu.png)

**Both methods flag the same physics drift.** Taking "drift" as a departure of more than 10% from the declared viscosity, the two methods agree on 7,753 of 7,760 points (Cohen's κ = 0.998).

![Drift agreement](figures/burgers_implied_nu_drift_confusion.png)

**The drift is real.** On about 22% of the reliably estimated points, the certified interval excludes any viscosity between 0 and 0.02, and on about 13% it is negative. The model looks smooth, but in these regions it does not behave like the laminar viscous Burgers fluid it was trained to represent.

## What this means

Using only the model's outputs, Moju reaches the same verdict as a formal certifier on where this model's physics holds and where it does not. Because it needs no access to the model's internals, the same audit applies to PINNs and other surrogates, and it is fast enough to run routinely.

## Scope

One model (1D Burgers FNO). The comparison covers the points Moju marks as reliable, about half the grid. Moju is an audit, not a certificate.

## Reproduce

Scripts, results and environment are in this folder. The full technical record, including the pre-registered analysis, all grids and limitations, is in [TECHNICAL_RECORD.md](TECHNICAL_RECORD.md).
