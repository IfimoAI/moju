"""One-call Torch module audit (`moju[torch]`)."""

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


def _to_numpy(v: Any):
    import numpy as np

    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    return np.asarray(v)


def audit_torch_module(
    module: Any,
    grid: Mapping[str, Any],
    *,
    laws: Optional[Sequence[Any]] = None,
    constants: Optional[Mapping[str, Any]] = None,
    constitutive_audit: Optional[Sequence[str]] = None,
    **engine_kwargs: Any,
) -> Dict[str, Any]:
    try:
        import torch
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "audit_torch_module requires PyTorch. Install with: pip install 'moju[torch]'"
        ) from err

    from moju.monitor import ResidualEngine, audit

    module.eval()
    with torch.no_grad():
        try:
            out = module(grid)
        except TypeError:
            out = module(**{k: v for k, v in grid.items() if not str(k).startswith("_")})

    if isinstance(out, Mapping):
        state = {k: _to_numpy(v) for k, v in out.items()}
    else:
        state = {"u": _to_numpy(out)}

    laws_l = _normalize_laws(laws) if laws is not None else [{"name": "burgers_equation"}]
    eng = ResidualEngine(
        laws=laws_l,
        constitutive_audit=list(constitutive_audit or []),
        constants=dict(constants or {}),
        **{k: v for k, v in engine_kwargs.items() if k != "torch_engine"},
    )
    residuals = eng.compute_residuals(state, weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)
