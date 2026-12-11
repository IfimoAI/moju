"""2.10.0 Item 5 — StatisticalConvergenceSpec."""

from __future__ import annotations

import numpy as np

from moju.monitor import ResidualEngine, StatisticalConvergenceSpec, audit
from moju.monitor.statistical_convergence import DEFAULT_DELTA_SETTLE


def _rep(q, **kw):
    eng = ResidualEngine(
        laws=[],
        statistical_convergence_specs=[StatisticalConvergenceSpec(series=q, name="q", **kw)],
    )
    state = {"q": q, "t": np.arange(q.size, dtype=float), "ht": 1.0}
    res = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=res)["statistical_convergence_reports"][0]


def test_stat_settled_and_interval():
    rng = np.random.default_rng(0)
    q = 1.5 + 0.02 * rng.normal(size=8192)
    r = _rep(q)
    assert r["verdict"] == "Settled"
    assert abs(r["mean"] - 1.5) <= r["error_half_width"]
    assert DEFAULT_DELTA_SETTLE == 0.02


def test_stat0_zero_mean_auto_scale():
    n = 16384
    q = np.zeros(n)
    i0 = int(0.2 * n)
    bl = (n - i0) // 10
    for k in range(10):
        a = i0 + k * bl
        b = i0 + (k + 1) * bl if k < 9 else n
        tt = np.arange(b - a, dtype=float)
        q[a:b] = 0.1 * np.sin(2 * np.pi * 4 * tt / max(b - a, 1))
    r = _rep(q)
    assert r["verdict"] == "Settled"
    assert r["settling_scale"] > 0.0


def test_drift_unsettled_sw_switching():
    t = np.linspace(0, 1, 8192)
    assert _rep(1.0 + 0.8 * t)["verdict"] == "Unsettled"
    q = np.zeros(8192)
    for i, level in enumerate([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]):
        q[i * 1024 : (i + 1) * 1024] = level
    assert _rep(q)["verdict"] == "Switching"


def test_delta_settle_overridable():
    rng = np.random.default_rng(1)
    q = 1.0 + 0.05 * rng.normal(size=4096)
    # Very tight delta should unsettle noisy series more often
    r = _rep(q, delta_settle=1e-6)
    assert r["delta_settle"] == 1e-6
