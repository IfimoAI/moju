# Strakeline S3 — oscillator implied C_m, C_v

`OscillatorSpec` recovers implied added-mass and damping coefficients \(C_m\) and
\(C_v\) from force / kinematic time series. These are **hydrodynamic force
coefficients identified from the force record**, not governing parameters of a
PDE (`OscillatorSpec` / related APIs unchanged). Full evaluation:
`docs/design/2.8.0-item-s3-results.md`.

## Limitation

Fixtures are **synthetic** single- and multi-frequency oscillators. Real CFD force
signals (harmonics, broadband noise, lock-in transitions) are **not** yet tested.
