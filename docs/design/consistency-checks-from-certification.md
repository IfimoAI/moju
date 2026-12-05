# Design note: consistency checks suggested by function-space certification

This is a proposal. It does not change Moju's API, and it is not an
implementation plan that has been scheduled. The numerical comparison with
Hsiang, George, and Anandkumar (arXiv:2611.09038, 2026) stopped at the
reproduction gate, so none of the thresholds below are fit to that run.

Moju stays an architecture-agnostic, sampled admissibility audit of the
outputs a surrogate actually produces. The paper's verifier is a formal
worst-case bound for supported architectures, mostly Fourier neural operators,
over a domain or an input set. A Moju tier is not that bound. Anything here
that needs weights, layer structure, or derivatives from inside the network is
an optional extra. The default audit remains a black box over arrays the user
already has.

The paper's own limits are part of the design. Residual certificates need a
closed-form strong-form PDE and smooth activations. Bounds that propagate an
input perturbation loosen quickly with depth, which is why the paper does not
certify robustness for an 8-layer spherical operator or for a multi-step
rollout. A residual bound becomes a solution-error bound only with a stability
estimate, and that estimate can be far from the observed error. A certificate
also needs a forcing that is defined everywhere, not only on a grid.

## a. Coverage check

An optional backend, for architectures the certificate supports, reports a
certified worst-case residual beside the residual Moju computed on the user's
samples, and flags a large gap between them.

The user still calls the ordinary audit. The extra result is a sidecar, not a
new tier.

```python
report = audit(engine.log)
gap = coverage_certificate(
    report,
    model=fno,                          # white-box; omitted => no sidecar
    law="poisson_equation",
    forcing=a0,                         # a callable, or arrays plus a declared interpolant
    norm="linf",                        # must be the norm the certificate states
    domain=(0.0, 1.0),
    gap_ratio=10.0,                     # user threshold; not calibrated here
)
# gap.certified_upper, gap.sampled_worst, gap.ratio, gap.flag
```

What it needs. White-box. The backend has to see an architecture it knows how
to enclose (in the paper: an FNO with a supported activation, or a spherical
FNO for a regional maximum). A black-box callable that returns field values is
not enough, because the certificate propagates bounds through layers and
through the integral in each spectral convolution. The user also has to name
the norm and the domain. Moju's default score is a scaled RMS, not an `L^∞`
or `L^2` residual bound, so the sidecar must reduce the same residual the
certificate reduces. Finite-difference derivatives inside Moju are not the
layerwise derivatives the certificate encloses. The sidecar should say which
derivative it used.

Cost. The paper's cheapest residual certificate, 1D Poisson at quadrature
resolution `2^{25}`, is about half a minute and 2 GiB on their GPU and about
3.5 minutes on the CPU used for the reproduction attempt. Two-dimensional
Poisson in the paper is several minutes and a few GiB. The weather regional
maximum is hours on a large GPU. This cannot sit on the default audit path.

Failure modes. An unsupported architecture, a ReLU where a second derivative
is required, or a forcing known only on a grid. A loose certificate flags a
gap that the samples did not miss. A tight certificate and a coarse sample
grid also flags a gap, which is the useful case, and the message has to say
"samples may have missed the worst point" rather than "the surrogate is
wrong." Discrete-grid evaluation and the continuum operator are different
objects; comparing them without saying so will raise false flags. Their
script does not enclose floating-point roundoff.

Effort. A narrow optional adapter for one 1D FNO residual, calling an external
certifier and printing the ratio, is a few weeks if the dependency and the
licence stay outside Moju's core install. Covering the paper's architectures
and PDEs is a multi-month research project. It should not be folded into
`audit`.

## b. Resolution-consistency check

Evaluate one surrogate on the same input at several grids and ask whether the
admissibility tier stays put.

```python
sweep = resolution_consistency(
    predict,                            # (x) -> field, black-box
    resolutions=(32, 64, 128, 256),
    law="poisson_equation",
    state_fn=pack_poisson,              # builds the arrays Moju already accepts
    periodic=False,
)
# sweep.tiers, sweep.stable, sweep.worst_abs
# stable means the same overall tier string at every resolution
```

What it needs. Black-box, as long as the user can evaluate the surrogate on a
grid Moju can difference, or can pass derivatives in. No weights. The finite
difference order, periodicity, and scoring stay at the audit defaults unless
the user overrides them. A stable verdict has to be defined before looking at
the sweep. The case-study plan used "the same overall tier at every listed
resolution."

Cost. One ordinary audit per resolution. Usually seconds to a minute for the
grids Moju already handles, dominated by the surrogate evaluation and the
finite differences, not by a verifier.

Failure modes. A tier change can be the finite-difference truncation on a
coarse grid, a real change in the discrete operator, or a boundary closure.
Those are different conclusions, and the check should report the worst
absolute residual next to the tier so a one-notch tier change on a flat
residual is visible. The paper's point stands here: a certificate at one
continuum operator does not automatically cover another grid's discrete
operator. This check does not create that coverage. It only says whether the
sampled verdict moved.

Effort. A few days for a helper and tests around the existing engine. No core
change. The helper can live in an example or a small optional module.

## c. Local robustness check

Perturb inputs the user cares about (inflow speed, Reynolds number, a geometry
parameter), re-run the audit, and separate a genuine physical bifurcation from
a surrogate that falls apart inside a regime where the physics does not.

The paper's robustness tube is a formal bound on the output of a supported
architecture. This check is the sampled version: it only says what happened on
the perturbations it drew.

A tier change is not, by itself, fragility. Vortex-induced vibration has a
real upper-to-lower branch switch near `U* ≈ 4.7` at Reynolds number 200. A
correct surrogate should change there. A surrogate that changes far from any
such point, while a reference solution does not, is a different finding.

```python
robust = local_robustness(
    predict,                            # (parameters) -> state, black-box
    base={"U_star": 4.0, "Re": 200.0},
    perturbations={"U_star": (-0.2, 0.2), "Re": (-5.0, 5.0)},
    n=32,
    law="momentum_navier_stokes",
    reference=reference_state,          # optional, same parameter samples
    bifurcation_map=[
        {"name": "upper_to_lower_branch", "U_star": (4.5, 5.0), "Re": (200, 200)},
    ],
)
# robust.label in {"stable", "declared_bifurcation", "fragile", "unresolved"}
```

Proposed rule, so the label is not a vibe:

- If the tier does not change on the drawn set, the label is `stable`. That
  is not a certificate over the whole box.
- If the tier changes and the parameter sample lies in a declared bifurcation
  region, the label is `declared_bifurcation`, whether or not a reference is
  present. The declaration is the user's, and it is printed with the result.
- If the tier changes, a reference audit is present, and the reference tier
  does not change, the label is `fragile`.
- If the tier changes and there is neither a matching declaration nor a
  reference, the label is `unresolved`. It is not called fragility, and it is
  not called physics.

What it needs. Black-box if the user supplies `predict`. White-box only if
someone later adds a search that differentiates through the surrogate. The
default is sampling, not projected gradient ascent. A declared map is data,
not a learned model. Reference data is optional and, when present, is audited
with the same law and the same grid settings.

Cost. `n` audits of the surrogate, plus `n` reference audits when a reference
is supplied. Same order as one batch of ordinary audits.

Failure modes. An undeclared bifurcation looks unresolved, which is the
conservative output, or looks fragile if a reference solver was run in a regime
where that solver is also wrong. A map that is too wide will hide fragility.
A map that is a single point will miss the switch. Perturbations that leave
the training measure can make both the surrogate and a cheap reference look
bad. The check has to list the samples, the tiers, and which clause fired.

Effort. About one to two weeks for the sampler, the four labels, and tests
with a synthetic bifurcation. The VIV map itself is user data, not something
Moju should hard-code. No core change.

## d. Rollout drift check

On a long autoregressive prediction, track drift in a time-integrated quantity
or a stated conserved quantity, and optionally re-audit the law residual along
the way.

The paper's KS rollout is the motivating picture: the certified residual stays
a narrow interval at every step, and the residual itself jumps by orders of
magnitude once the field develops sharp gradients. A sampled audit can see
that jump on the frames it is given. It cannot promise the jump is the worst
case between frames.

```python
drift = rollout_drift(
    frames,                             # sequence of states, black-box output
    dt=0.1,
    conserved=[("mass", mass_of), ("energy", energy_of)],
    law="burgers_equation",             # optional full audit every `stride` frames
    stride=5,
    window=25,
)
# drift.series[name]: value at each frame
# drift.relative_change[name]
# drift.residual_worst: list, only on audited frames
```

What it needs. Black-box. The user passes frames and the callables that turn a
frame into the scalar they claim is conserved or integrated. Moju does not
infer the right conserved quantity from the architecture. A law audit on a
subset of frames reuses the existing engine. An optional white-box certifier
for the whole rollout is the paper's setting and, as they note, is exactly
where perturbation bounds become too loose to be informative. That path stays
optional and off by default.

Cost. One reduction per frame for the scalars, plus a full audit every
`stride` frames. For a few dozen frames this is an ordinary batch. It is not
the cost of certifying every step.

Failure modes. Chaotic growth can be the equation rather than a broken
surrogate. A conserved quantity can drift because the time integrator drifts,
because the frame spacing is wrong, or because `mass_of` is the wrong
functional. A quiet integral can hide a large local residual, so the residual
audit on a stride should not be replaced by the integral alone. The check
reports the series. It does not invent a pass/fail tolerance; the user sets
one, or the report stays descriptive.

Effort. About a week for the series, the relative change, and a strided call
into the existing audit. No core change.

## What stays out of the core

The default path remains: arrays in, law residuals and a tier out, for any
architecture that can produce those arrays. Coverage certificates, weight
access, and adversarial search inside an input set are opt-in and absent
unless the user passes a model object this helper knows. Resolution sweeps,
input perturbations, and rollout series are black-box helpers. They can ship
beside the audit without becoming a second verifier, and without calling a
sampled tier a certificate.
