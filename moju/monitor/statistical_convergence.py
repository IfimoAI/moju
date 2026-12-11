"""
Statistical convergence diagnostics for monitored time series (Moju 2.10.0 Item 5).

Layer-3 only — never enters the headline admissibility score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np

D_MIN = 0.20
L_MIN = 0.40
M_BLOCKS = 10
DEFAULT_DELTA_SETTLE = 0.02
SWITCH_SIGN_RATE = 0.40
# Bimodality proxy: Ashman-like separation of two Gaussian mixture moments on block means.
BIMODALITY_CUTOFF = 2.0
EPS = 1e-30


@dataclass
class StatisticalConvergenceSpec:
    series: Any = None  # array, callable, or None if state_key
    state_key: Optional[str] = None
    t_range: Optional[Tuple[float, float]] = None
    scale: Union[str, float] = "auto"  # auto|mean|rms|amplitude|float
    delta_settle: float = DEFAULT_DELTA_SETTLE
    name: str = "stat_conv"


def _resolve_series(spec: StatisticalConvergenceSpec, state: Mapping[str, Any]) -> np.ndarray:
    if callable(spec.series):
        q = np.asarray(spec.series(state), dtype=float).reshape(-1)
    elif isinstance(spec.series, str):
        q = np.asarray(state[spec.series], dtype=float).reshape(-1)
    elif spec.series is not None:
        q = np.asarray(spec.series, dtype=float).reshape(-1)
    elif spec.state_key is not None:
        q = np.asarray(state[spec.state_key], dtype=float).reshape(-1)
    else:
        raise ValueError("StatisticalConvergenceSpec needs series or state_key")
    return q


def _settling_scale(q: np.ndarray, scale: Union[str, float]) -> float:
    q = np.asarray(q, dtype=float).reshape(-1)
    mean = float(np.mean(q))
    demean = q - mean
    rms = float(np.sqrt(np.mean(demean**2)))
    amp = 0.5 * float(np.max(q) - np.min(q)) if q.size else 0.0
    if isinstance(scale, (int, float)) and not isinstance(scale, bool):
        return float(abs(scale))
    key = str(scale).strip().lower()
    if key == "mean":
        return float(abs(mean))
    if key == "rms":
        return float(rms)
    if key == "amplitude":
        return float(amp)
    # auto (amendment 5a default)
    return float(max(abs(mean), rms))


def _lag1(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size < 3:
        return 0.0
    a, b = x[:-1], x[1:]
    if float(np.std(a)) < EPS or float(np.std(b)) < EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _neff(n: int, rho1: float) -> float:
    rho = float(np.clip(rho1, -0.99, 0.99))
    return float(np.clip(n * (1.0 - rho) / (1.0 + rho), 2.0, float(n)))


def _student_t_ppf_095(df: float) -> float:
    from scipy.stats import t as student_t

    return float(student_t.ppf(0.95, float(max(df, 1.0))))


def _bimodality_proxy(block_means: np.ndarray) -> float:
    """
    Ashman D for a 2-component split at the median of block means.

    D = |μ1−μ2| / sqrt((σ1²+σ2²)/2). Large D ⇒ bimodal.
    """
    x = np.asarray(block_means, dtype=float).reshape(-1)
    if x.size < 4:
        return 0.0
    med = float(np.median(x))
    a = x[x <= med]
    b = x[x > med]
    if a.size < 2 or b.size < 2:
        return 0.0
    sa = float(np.var(a, ddof=1))
    sb = float(np.var(b, ddof=1))
    den = np.sqrt(max((sa + sb) / 2.0, EPS))
    return float(abs(float(np.mean(a)) - float(np.mean(b))) / den)


def evaluate_statistical_convergence(
    state: Mapping[str, Any],
    specs: Sequence[StatisticalConvergenceSpec],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        q_full = _resolve_series(spec, state)
        n = int(q_full.size)
        t = np.arange(n, dtype=float)
        if "t" in state:
            t_cand = np.asarray(state["t"], dtype=float).reshape(-1)
            if t_cand.size == n:
                t = t_cand
        dt = float(state.get("ht") or state.get("dt") or (t[1] - t[0] if n > 1 else 1.0))

        if spec.t_range is not None:
            t0, t1 = float(spec.t_range[0]), float(spec.t_range[1])
            mask = (t >= t0) & (t <= t1)
            if not np.any(mask):
                rows.append(
                    {
                        "name": spec.name,
                        "verdict": "Not assessable",
                        "reason": "empty_t_range",
                        "identifiable": False,
                    }
                )
                continue
            i0 = int(np.argmax(mask))
            i1 = int(n - np.argmax(mask[::-1]))
            window_source = "user"
        else:
            i0 = int(np.floor(D_MIN * n))
            i1 = n
            window_source = "discard_dmin"

        q = q_full[i0:i1]
        n_win = int(q.size)
        if n_win < max(16, int(np.ceil(L_MIN * n))):
            rows.append(
                {
                    "name": spec.name,
                    "verdict": "Not assessable",
                    "reason": "remaining_too_short",
                    "window_source": window_source,
                    "t_range_used": (float(t[i0]), float(t[min(i1, n) - 1])),
                    "n_window": n_win,
                    "identifiable": False,
                }
            )
            continue

        S = _settling_scale(q, spec.scale)
        delta = float(spec.delta_settle)
        # M equal blocks
        M = M_BLOCKS
        bl = n_win // M
        if bl < 2:
            rows.append(
                {
                    "name": spec.name,
                    "verdict": "Not assessable",
                    "reason": "blocks_too_short",
                    "window_source": window_source,
                    "identifiable": False,
                }
            )
            continue
        block_means = np.array(
            [float(np.mean(q[k * bl : (k + 1) * bl if k < M - 1 else n_win])) for k in range(M)],
            dtype=float,
        )
        # Settled: last M/2 successive changes ≤ delta
        half = M // 2
        last = block_means[half:]
        rel_changes = []
        for j in range(len(last) - 1):
            rel_changes.append(abs(last[j + 1] - last[j]) / (S + EPS))
        max_rel = float(max(rel_changes)) if rel_changes else float("inf")
        settled = max_rel <= delta

        # Switching: successive block-mean *trend reversals* (not zero-crossings of
        # noise around the mean — those fire on every stationary series).
        diffs = np.diff(block_means)
        if diffs.size >= 2:
            nz = diffs[np.abs(diffs) > EPS * (S + 1.0)]
            if nz.size >= 2:
                sign_rate = float(np.mean(nz[1:] * nz[:-1] < 0.0))
            else:
                sign_rate = 0.0
        else:
            sign_rate = 0.0
        bimod = _bimodality_proxy(block_means)
        level_sep = float(np.max(block_means) - np.min(block_means)) / (S + EPS)
        # Require distinct levels so linear drift (high Ashman-D, few reversals) is Unsettled.
        switching = level_sep >= 0.5 and (
            sign_rate >= SWITCH_SIGN_RATE or bimod >= BIMODALITY_CUTOFF
        )

        if settled:
            verdict = "Settled"
        elif switching:
            verdict = "Switching"
        else:
            verdict = "Unsettled"

        # Mean + Student-t half-width on window (amendment 5b)
        demean = q - float(np.mean(q))
        rho1 = _lag1(demean)
        ne = _neff(n_win, rho1)
        s = float(np.std(q, ddof=1)) if n_win > 1 else 0.0
        se = s / np.sqrt(ne)
        half_w = _student_t_ppf_095(ne - 1.0) * se

        rows.append(
            {
                "name": spec.name,
                "verdict": verdict,
                "identifiable": True,
                "mean": float(np.mean(q)),
                "error_half_width": float(half_w),
                "n_eff": float(ne),
                "rho1": float(rho1),
                "settling_scale": float(S),
                "scale_mode": spec.scale if not isinstance(spec.scale, float) else "numeric",
                "delta_settle": delta,
                "max_rel_block_change": max_rel,
                "sign_change_rate": sign_rate,
                "bimodality_proxy": bimod,
                "window_source": window_source,
                "t_range_used": (float(t[i0]), float(t[min(i1, n) - 1])),
                "n_window": n_win,
                "block_means": block_means.tolist(),
                "dt": dt,
            }
        )
    return rows


def attach_statistical_convergence(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    statistical_convergence_specs: Sequence[Any],
) -> List[Dict[str, Any]]:
    specs = [
        s if isinstance(s, StatisticalConvergenceSpec) else StatisticalConvergenceSpec(**dict(s))
        for s in statistical_convergence_specs
    ]
    rows = evaluate_statistical_convergence(state, specs)
    bucket = residuals.setdefault("statistical_convergence", {})
    for row in rows:
        # Diagnostic residual placeholder — does not enter admissibility.
        bucket[row["name"]] = np.asarray([0.0], dtype=float)
        row["residual_key"] = f"statistical_convergence/{row['name']}"
    return rows


__all__ = [
    "StatisticalConvergenceSpec",
    "D_MIN",
    "L_MIN",
    "M_BLOCKS",
    "DEFAULT_DELTA_SETTLE",
    "SWITCH_SIGN_RATE",
    "BIMODALITY_CUTOFF",
    "evaluate_statistical_convergence",
    "attach_statistical_convergence",
]
