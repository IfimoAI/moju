"""Moju audit callback for tiny JAX/Torch training loops (Moju 2.6.0 §6)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class MojuAuditCallback:
    """
    Call ``on_step(step, state_pred)`` every ``every_n_steps``.

    Logs admissibility score/tier, implied medians, and optional ``±Y`` summaries
    when ``implied_error_estimates`` is enabled in ``engine_kwargs`` / constants.
    """

    def __init__(
        self,
        *,
        engine_kwargs: Optional[Mapping[str, Any]] = None,
        every_n_steps: int = 100,
        loggers: Sequence[str] = ("tensorboard", "wandb"),
        laws: Optional[Sequence[Any]] = None,
        constants: Optional[Mapping[str, Any]] = None,
    ):
        self.every_n_steps = int(every_n_steps)
        self.engine_kwargs = dict(engine_kwargs or {})
        self.loggers = tuple(loggers)
        self.laws = list(laws) if laws is not None else [{"name": "fourier_conduction"}]
        self.constants = dict(constants or {})
        self.events: List[Dict[str, Any]] = []
        self._tb_writer = None
        self._wandb = None

    def _lazy_loggers(self) -> None:
        if "tensorboard" in self.loggers and self._tb_writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore

                self._tb_writer = SummaryWriter(log_dir=None)
            except Exception:
                try:
                    from tensorboardX import SummaryWriter  # type: ignore

                    self._tb_writer = SummaryWriter()
                except Exception:
                    self._tb_writer = False  # disabled
        if "wandb" in self.loggers and self._wandb is None:
            try:
                import wandb  # noqa: F401

                # Offline / disabled by default in CI — store handle only if already initialized
                self._wandb = wandb if getattr(wandb, "run", None) is not None else False
            except Exception:
                self._wandb = False

    def on_step(self, step: int, state_pred: Mapping[str, Any]) -> None:
        if int(step) % self.every_n_steps != 0:
            return
        from moju.monitor import ResidualEngine, audit
        import numpy as np

        state_full = {k: np.asarray(v) for k, v in state_pred.items()}
        # Avoid coord keys colliding with scalar law constants (e.g. Fourier ``t``).
        state = {
            k: v
            for k, v in state_full.items()
            if not (k in self.constants and np.asarray(v).ndim >= 1 and np.asarray(v).size > 1)
        }
        eng = ResidualEngine(
            laws=self.laws,
            constants=self.constants,
            **{
                k: v
                for k, v in self.engine_kwargs.items()
                if k not in ("weighted_norms",)
            },
        )
        residuals = eng.compute_residuals(
            state, weighted_norms=self.engine_kwargs.get("weighted_norms", False)
        )
        report = audit(eng.log, last_residual_dict=residuals)
        payload: Dict[str, Any] = {
            "step": int(step),
            "admissibility_score": report.get("overall_admissibility_score"),
            "admissibility_level": report.get("overall_admissibility_level"),
        }
        # Implied summaries from closure_debug when present
        cd = (residuals or {}).get("closure_debug") or {}
        implied_vals = []
        y_vals = []
        for _bn, dbg in cd.items():
            if not isinstance(dbg, dict):
                continue
            if "implied_error_value" in dbg:
                import numpy as _np

                v = _np.asarray(dbg["implied_error_value"])
                implied_vals.append(float(_np.nanmedian(v)))
                payload["implied_median"] = implied_vals[-1]
            if "error_half_width" in dbg:
                import numpy as _np

                y = _np.asarray(dbg["error_half_width"])
                y_vals.append(float(_np.nanmedian(y)))
                payload["error_half_width"] = y_vals[-1]
            if "coarse_grid_warning" in dbg:
                payload["coarse_grid_warning"] = bool(
                    (dbg.get("coarse_grid_warning") or {}).get("triggered")
                )
        # Fallback: free-function estimate when engine did not attach Y
        if (
            self.engine_kwargs.get("implied_error_estimates")
            and "error_half_width" not in payload
        ):
            from moju.monitor.implied_error_estimates import estimate_implied_error
            import numpy as _np

            law_name = None
            if self.laws and isinstance(self.laws[0], dict):
                law_name = self.laws[0].get("name")
            elif self.laws and isinstance(self.laws[0], str):
                law_name = self.laws[0]
            if law_name:
                est = estimate_implied_error(
                    state, self.constants, law_name=str(law_name), fd_order=4, periodic=False
                )
                if est is not None:
                    payload["implied_median"] = float(_np.nanmedian(_np.asarray(est.value)))
                    payload["error_half_width"] = float(
                        _np.nanmedian(_np.asarray(est.error_half_width))
                    )
                    implied_vals.append(payload["implied_median"])
                    y_vals.append(payload["error_half_width"])
        # Fallback: free-function estimate when engine did not attach Y
        if (
            self.engine_kwargs.get("implied_error_estimates")
            and "error_half_width" not in payload
        ):
            from moju.monitor.implied_error_estimates import estimate_implied_error
            import numpy as _np

            law_name = None
            if self.laws and isinstance(self.laws[0], dict):
                law_name = self.laws[0].get("name")
            elif self.laws and isinstance(self.laws[0], str):
                law_name = self.laws[0]
            if law_name:
                est = estimate_implied_error(
                    state, self.constants, law_name=str(law_name), fd_order=4, periodic=False
                )
                if est is not None:
                    payload["implied_median"] = float(_np.nanmedian(_np.asarray(est.value)))
                    payload["error_half_width"] = float(
                        _np.nanmedian(_np.asarray(est.error_half_width))
                    )
                    implied_vals.append(payload["implied_median"])
                    y_vals.append(payload["error_half_width"])
        # Always include implied_* key for criterion 1 even if empty
        if "implied_median" not in payload:
            payload["implied_median"] = float("nan")
        payload["implied_n"] = len(implied_vals)
        self.events.append(payload)
        self._lazy_loggers()
        if self._tb_writer not in (None, False):
            try:
                self._tb_writer.add_scalar(
                    "moju/admissibility_score", float(payload["admissibility_score"] or 0.0), step
                )
            except Exception:
                pass
        if self._wandb not in (None, False):
            try:
                self._wandb.log({"moju/admissibility_score": payload["admissibility_score"]}, step=step)
            except Exception:
                pass
