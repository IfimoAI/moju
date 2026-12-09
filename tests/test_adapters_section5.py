"""
§5 acceptance: adapters / loaders (Moju 2.6.0 PR E).

Criteria (fixed before results):
1. Each adapter CI test: ≤2-layer toy model, one-call audit, overall_admissibility_score finite.
2. Bare `import moju` does not import neuraloperator / physicsnemo / dataset downloaders.
3. Dataset tests: skip if data missing; if present, report has required keys.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor.analytic_flows import cole_hopf_burgers_1d, fourier_heat_1d


def test_import_moju_does_not_pull_optional_adapters():
    for name in (
        "neuraloperator",
        "physicsnemo",
        "moju.datasets.pdebench",
        "moju.datasets.the_well",
        "moju.adapters.neuraloperator_adapter",
        "moju.adapters.physicsnemo_adapter",
    ):
        sys.modules.pop(name, None)
    import moju  # noqa: F401

    assert "neuraloperator" not in sys.modules
    assert "physicsnemo" not in sys.modules
    assert "moju.datasets.pdebench" not in sys.modules
    assert "moju.datasets.the_well" not in sys.modules


def test_neuraloperator_adapter_toy_model():
    from moju.adapters import audit_neuraloperator_model

    nx, nt = 32, 17
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 5.0, nt)
    Tm, Xm = np.meshgrid(t, x, indexing="ij")
    fields = fourier_heat_1d(jnp.asarray(Xm), jnp.asarray(Tm), alpha=0.1)

    class ToyNO:
        def __init__(self):
            self.w = 1.0

        def forward(self, grid):
            return {
                "T": np.asarray(fields["T"]) * self.w,
                "T_t": np.asarray(fields["T_t"]) * self.w,
                "T_laplacian": np.asarray(fields["T_laplacian"]) * self.w,
            }

    report = audit_neuraloperator_model(
        ToyNO(),
        {"x": x, "t": t},
        laws=["fourier_conduction"],
        constants={"fo": 0.1, "L": 1.0, "t": 1.0, "alpha": 0.1},
    )
    score = report.get("overall_admissibility_score")
    assert score is not None and math.isfinite(float(score))


def test_physicsnemo_adapter_toy_model():
    from moju.adapters import audit_physicsnemo_model
    from moju.piratio.laws import Laws
    import inspect

    # Burgers law needs the full Path-A package; use Fourier for a lean toy instead.
    nx, nt = 32, 17
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 5.0, nt)
    Tm, Xm = np.meshgrid(t, x, indexing="ij")
    fields = fourier_heat_1d(jnp.asarray(Xm), jnp.asarray(Tm), alpha=0.1)

    class ToyPNM:
        def __call__(self, grid):
            return {
                "T": np.asarray(fields["T"]),
                "T_t": np.asarray(fields["T_t"]),
                "T_laplacian": np.asarray(fields["T_laplacian"]),
            }

    report = audit_physicsnemo_model(
        ToyPNM(),
        {"x": x, "t": t},
        laws=["fourier_conduction"],
        constants={"fo": 0.1, "L": 1.0, "t": 1.0},
    )
    score = report.get("overall_admissibility_score")
    assert score is not None and math.isfinite(float(score))


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch not installed"
)
def test_torch_adapter_toy_model():
    import torch
    from moju.adapters import audit_torch_module

    nx, nt = 32, 17
    x = torch.linspace(0.0, 1.0, nx)
    t = torch.linspace(0.0, 5.0, nt)
    Tm, Xm = torch.meshgrid(t, x, indexing="ij")
    fields = fourier_heat_1d(
        jnp.asarray(Xm.numpy()), jnp.asarray(Tm.numpy()), alpha=0.1
    )
    T = torch.tensor(np.asarray(fields["T"]), dtype=torch.float64)
    Tt = torch.tensor(np.asarray(fields["T_t"]), dtype=torch.float64)
    Tlap = torch.tensor(np.asarray(fields["T_laplacian"]), dtype=torch.float64)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, grid):
            s = self.scale
            return {"T": T * s, "T_t": Tt * s, "T_laplacian": Tlap * s}

    report = audit_torch_module(
        Tiny(),
        {"x": x, "t": t},
        laws=["fourier_conduction"],
        constants={"fo": 0.1, "L": 1.0, "t": 1.0},
    )
    score = report.get("overall_admissibility_score")
    assert score is not None and math.isfinite(float(score))


def test_dataset_loaders_skip_when_missing():
    from moju.datasets import load_pdebench_sample, load_the_well_sample
    from moju.monitor import ResidualEngine, audit

    with pytest.raises(FileNotFoundError):
        load_pdebench_sample("no_such_dataset_moju_ci", root="/tmp/moju_missing_pdebench")
    with pytest.raises(FileNotFoundError):
        load_the_well_sample("no_such_dataset_moju_ci", root="/tmp/moju_missing_well")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "demo").mkdir()
        x = np.linspace(0, 1, 16)
        t = np.linspace(0, 1, 8)
        Tm, Xm = np.meshgrid(t, x, indexing="ij")
        fields = fourier_heat_1d(jnp.asarray(Xm), jnp.asarray(Tm), alpha=0.1)
        np.savez(
            root / "demo" / "sample_0.npz",
            T=np.asarray(fields["T"]),
            T_t=np.asarray(fields["T_t"]),
            T_laplacian=np.asarray(fields["T_laplacian"]),
            x=x,
            t=t,
        )
        state = load_pdebench_sample("demo", root=str(root))
        assert "T" in state
        eng = ResidualEngine(
            laws=[{"name": "fourier_conduction"}],
            constants={"fo": 0.1, "L": 1.0, "t": 1.0},
        )
        residuals = eng.compute_residuals(
            {k: state[k] for k in ("T", "T_t", "T_laplacian")},
            weighted_norms=False,
        )
        report = audit(eng.log, last_residual_dict=residuals)
        assert "overall_admissibility_score" in report
        assert "per_key" in report
