# Experimental features

Moju’s package classifier is **Development Status :: 5 - Production/Stable** for
the default audit path. The following opt-in surfaces are labelled
**experimental** in their module docstring and tutorial (or equivalent docs).
Defaults leave them off.

| Feature | Label location |
|---------|----------------|
| `implied_identifiability="calibrated_patch"` | `moju/monitor/implied_calibrated_patch.py` module docstring; [`docs/tutorials/calibrated-patch-verdicts.md`](tutorials/calibrated-patch-verdicts.md); [`docs/tutorials/strakeline-cylinder-pack.md`](tutorials/strakeline-cylinder-pack.md) §6 |

`calibrated_patch` still concerns **governing parameters** inferred pointwise from
the field and compared with their declared values (coefficients of the governing
equations, not turbulence or eddy viscosity). Only the identifiability path is
experimental; the meaning of those parameters is unchanged.

No other shipped public APIs were found unmarked while advertising experimental
behaviour. If you add an experimental API, label the module docstring and the
user-facing tutorial in the same change.
