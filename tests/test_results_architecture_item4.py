"""2.10.0 Item 4 — results architecture schema 2.2."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor import (
    PROFILE_CHECK_SETS,
    REPORT_SCHEMA_VERSION,
    ResidualEngine,
    audit,
    report_json_schema,
    resolve_profile,
    write_report_card,
)
from moju.monitor.profiles import CONSISTENCY_CHECKS, FSI_CHECKS


def _burgers_engine_state():
    x = jnp.linspace(0.0, 1.0, 32)
    u = jnp.sin(jnp.pi * x)
    state = {
        "x": x,
        "u": u,
        "u_t": -0.01 * (jnp.pi**2) * jnp.sin(jnp.pi * x),
        "u_grad": (jnp.pi * jnp.cos(jnp.pi * x))[..., None],
        "u_laplacian": -(jnp.pi**2) * jnp.sin(jnp.pi * x),
        "re": 100.0,
        "U": 1.0,
        "L": 1.0,
    }
    eng = ResidualEngine(
        laws=[
            {
                "name": "burgers_equation",
                "state_map": {
                    "u": "u",
                    "u_t": "u_t",
                    "u_grad": "u_grad",
                    "u_laplacian": "u_laplacian",
                    "re": "re",
                    "U": "U",
                    "L": "L",
                },
            }
        ],
        constants={"U": 1.0, "L": 1.0},
        law_implied_audits=True,
    )
    return eng, state


def _core_fields(report: dict) -> dict:
    return {
        "overall_admissibility_score": report.get("overall_admissibility_score"),
        "overall_admissibility_level": report.get("overall_admissibility_level"),
        "per_category": dict(report.get("per_category") or {}),
        "per_key_scores": {
            k: (v or {}).get("admissibility_score")
            for k, v in (report.get("per_key") or {}).items()
        },
    }


def test_schema_version_is_2_2():
    assert REPORT_SCHEMA_VERSION == "2.2"


def test_r1_core_scores_stable_across_profiles():
    eng, state = _burgers_engine_state()
    res = eng.compute_residuals(state, run_mode="eval")
    r0 = audit(eng.log, last_residual_dict=res)
    r1 = audit(eng.log, last_residual_dict=res, profile="core")
    r2 = audit(eng.log, last_residual_dict=res, profile="consistency")
    assert _core_fields(r0) == _core_fields(r1) == _core_fields(r2)
    assert r0["profile"] == "core"
    assert "credibility_summary" not in r0
    assert r2["profile"] == "consistency"
    assert r2.get("credibility_summary") in ("no_issues", "issues_found")


def test_r3_profile_check_sets():
    assert resolve_profile(None) == ("core", "core-2026.1")
    assert resolve_profile("credibility-2026.1")[0] == "credibility"
    assert PROFILE_CHECK_SETS["core"] == frozenset()
    assert PROFILE_CHECK_SETS["consistency"] == CONSISTENCY_CHECKS
    assert PROFILE_CHECK_SETS["fsi"] == FSI_CHECKS
    assert "statistical_convergence" in PROFILE_CHECK_SETS["credibility"]
    assert "oscillator" in PROFILE_CHECK_SETS["full"]


def test_r2_r4_jsonschema_roundtrip():
    jsonschema = pytest.importorskip("jsonschema")
    eng, state = _burgers_engine_state()
    res = eng.compute_residuals(state, run_mode="eval")
    report = audit(eng.log, last_residual_dict=res, profile="full")
    schema = report_json_schema()
    assert schema["properties"]["schema_version"]["const"] == "2.2"

    def _jsonable(obj):
        if isinstance(obj, dict):
            return {k: _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        if isinstance(obj, (np.ndarray, jnp.ndarray)):
            return np.asarray(obj).tolist()
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if obj is None or isinstance(obj, str):
            return obj
        return str(obj)

    payload = _jsonable(report)
    jsonschema.validate(payload, schema)
    reloaded = json.loads(json.dumps(payload))
    jsonschema.validate(reloaded, schema)
    assert _core_fields(reloaded) == _core_fields(report)


def test_r5_report_card(tmp_path: Path):
    eng, state = _burgers_engine_state()
    res = eng.compute_residuals(state, run_mode="eval")
    report = audit(eng.log, last_residual_dict=res, profile="consistency")
    html_path = write_report_card(report, tmp_path / "card.html", fmt="html")
    md_path = write_report_card(report, tmp_path / "card.md", fmt="md")
    html = html_path.read_text()
    md = md_path.read_text()
    assert "Overall admissibility" in html and "Check panel" in html
    assert "Overall admissibility" in md and "Checks by layer" in md
    assert len(html) > 200 and len(md) > 100
