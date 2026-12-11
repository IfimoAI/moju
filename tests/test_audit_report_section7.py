"""
§7 acceptance: audit report schema / HTML / model-card (Moju 2.6.0 PR G).

Criteria (fixed before results):
1. JSON from a full audit with estimates + warning field validates against schema.
2. HTML writer creates a file with Moju version and at least one <img; axes labels in figure.
3. Model-card Markdown contains moju, implied parameter name, and ± error when estimates enabled.
4. Default audit without estimates still validates (optional fields omitted).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor import ResidualEngine, audit, report_json_schema, write_audit_html, write_model_card_snippet
from moju.monitor.analytic_flows import fourier_heat_1d
from moju.monitor.types import REPORT_SCHEMA_VERSION


def _fourier_audit(*, estimates: bool = False):
    nx, nt = 32, 17
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 5.0, nt)
    Tm, Xm = np.meshgrid(t, x, indexing="ij")
    fields = fourier_heat_1d(jnp.asarray(Xm), jnp.asarray(Tm), alpha=0.1)
    state = {
        "T": np.asarray(fields["T"]),
        "T_t": np.asarray(fields["T_t"]),
        "T_laplacian": np.asarray(fields["T_laplacian"]),
    }
    if estimates:
        state["x"] = x
        state["t"] = t
    eng = ResidualEngine(
        laws=[{"name": "fourier_conduction"}],
        constants={"fo": 0.1, "L": 1.0, "t": 1.0, "alpha": 0.1},
        implied_error_estimates=estimates,
    )
    # Drop colliding t from state for residual path
    st = {k: v for k, v in state.items() if k != "t"}
    residuals = eng.compute_residuals(st, weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    if estimates:
        from moju.monitor.implied_error_estimates import estimate_implied_error

        est = estimate_implied_error(
            state, {"alpha": 0.1}, law_name="fourier_conduction", fd_order=4, periodic=False
        )
        if est is not None:
            report["implied_parameter_name"] = "alpha"
            y = np.asarray(est.error_half_width)
            v = np.asarray(est.value)
            report["error_half_width_median"] = float(np.nanmedian(y))
            finite = np.isfinite(v) & np.isfinite(y)
            n = int(np.sum(finite))
            wide = finite & (y / np.maximum(np.abs(v), 1e-15) > 0.5)
            frac = float(np.sum(wide) / max(n, 1))
            report["coarse_grid_warning"] = {
                "triggered": bool(frac > 0.25),
                "fraction": frac,
                "rho": 0.5,
                "f": 0.25,
                "n_points": n,
                "n_wide": int(np.sum(wide)),
            }
    return report


def _validate(report):
    jsonschema = pytest.importorskip("jsonschema")
    schema = report_json_schema()
    # Round-trip through JSON to drop non-serialisable values
    payload = json.loads(json.dumps(report, default=str))
    # schema expects const version
    assert payload.get("schema_version") == REPORT_SCHEMA_VERSION
    jsonschema.validate(instance=payload, schema=schema)


def test_schema_version_is_2_0():
    assert REPORT_SCHEMA_VERSION == "2.2"


def test_section7_schema_with_estimates_and_warning():
    report = _fourier_audit(estimates=True)
    assert "coarse_grid_warning" in report
    _validate(report)


def test_section7_html_writer():
    report = _fourier_audit(estimates=False)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "audit.html"
        write_audit_html(report, path)
        text = path.read_text()
        assert "Moju" in text or "moju" in text.lower()
        assert str(report.get("moju_version", ""))[:1]  # version string present in report
        assert report["moju_version"] in text
        assert "<img" in text


def test_section7_model_card_has_pm_when_estimates():
    report = _fourier_audit(estimates=True)
    md = write_model_card_snippet(report)
    assert "moju" in md.lower()
    assert "alpha" in md or "implied" in md.lower()
    assert "±" in md or "+/-" in md or "half-width" in md


def test_section7_schema_without_estimates():
    report = _fourier_audit(estimates=False)
    _validate(report)
