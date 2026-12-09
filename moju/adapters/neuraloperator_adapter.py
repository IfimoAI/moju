"""Neural Operator adapter (`moju[neuraloperator]`)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence


def _normalize_laws(laws):
    out = []
    for item in laws or []:
        if isinstance(item, str):
            out.append({"name": item})
        else:
            out.append(item)
    return out


def audit_neuraloperator_model(
    model: Any,
    grid: Mapping[str, Any],
    *,
    laws: Optional[Sequence[Any]] = None,
    constants: Optional[Mapping[str, Any]] = None,
    constitutive_audit: Optional[Sequence[str]] = None,
    **engine_kwargs: Any,
) -> Dict[str, Any]:
    """Audit a Neural Operator–style model (callable / ``.forward``)."""
    try:
        import neuraloperator  # noqa: F401
    except ImportError:
        pass

    from moju.monitor import ResidualEngine
    import numpy as np

    if callable(model):
        out = model(grid)
    elif hasattr(model, "forward"):
        out = model.forward(grid)
    else:
        raise TypeError("model must be callable or expose .forward(grid)")

    if isinstance(out, Mapping):
        state = {k: np.asarray(v) for k, v in out.items()}
    else:
        state = {"u": np.asarray(out)}

    laws_l = _normalize_laws(laws) if laws is not None else [{"name": "fourier_conduction"}]
    eng = ResidualEngine(
        laws=laws_l,
        constitutive_audit=list(constitutive_audit or []),
        constants=dict(constants or {}),
        **engine_kwargs,
    )
    from moju.monitor import audit
    residuals = eng.compute_residuals(state, weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)
