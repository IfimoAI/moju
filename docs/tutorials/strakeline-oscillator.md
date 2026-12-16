# Strakeline S3 — oscillator implied C_m, C_v

`OscillatorSpec` recovers implied added-mass and damping coefficients from force /
kinematic time series. These are **governing parameters** of the oscillator model
**inferred from the signals and compared with their declared values** — model
coefficients, not a turbulence or eddy viscosity (`implied_*` / `OscillatorSpec`
APIs unchanged). Full evaluation: `docs/design/2.8.0-item-s3-results.md`.

## Limitation

Fixtures are **synthetic** single- and multi-frequency oscillators. Real CFD force
signals (harmonics, broadband noise, lock-in transitions) are **not** yet tested.
