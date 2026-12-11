"""
§4 acceptance: agent interface — schema 2.1, CLI, optional MCP (Moju 2.7.0 item 4).

Pre-registered criteria (docs/design/2.7.0-plan.md §4.4):
4A Schema 2.1 validates default 2.6.0-style audit
4B Round trip audit → JSON → reload validates
4C CLI `--json` matches schema on a registered tiny config
4D MCP smoke (extra installed): tools + one audit; no network
4E `import moju` does not import MCP SDK
4F Defaults / library behaviour unchanged vs fingerprints (smoke via 4A)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import moju
from moju.monitor import ResidualEngine, audit, report_json_schema
from moju.monitor.types import REPORT_SCHEMA_VERSION


def _tiny_state():
    L, rho, cp, k = 0.02, 2700.0, 900.0, 200.0
    alpha = k / (rho * cp)
    x = jnp.linspace(0.0, L, 16)
    T_lap = jnp.ones_like(x) * (40.0 / L**2)
    return {
        "x": np.asarray(x),
        "T": np.asarray(300.0 + 20.0 * (1.0 - x / L) ** 2),
        "T_t": np.asarray(alpha * T_lap),
        "T_laplacian": np.asarray(T_lap),
        "L": np.asarray(jnp.ones_like(x) * L),
        "k": np.asarray(jnp.ones_like(x) * k),
        "rho": np.asarray(jnp.ones_like(x) * rho),
        "cp": np.asarray(jnp.ones_like(x) * cp),
        "alpha": np.asarray(jnp.ones_like(x) * alpha),
    }


def _engine_kwargs(state):
    return {
        "laws": [{"name": "fourier_conduction"}],
        "constants": {
            "alpha": float(np.asarray(state["alpha"]).reshape(-1)[0]),
            "fo": float(np.asarray(state["alpha"]).reshape(-1)[0]),
            "L": 1.0,
            "t": 1.0,
        },
    }


def _default_audit():
    state = _tiny_state()
    eng = ResidualEngine(**_engine_kwargs(state))
    residuals = eng.compute_residuals(state, weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)


def _validate(payload):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(payload, report_json_schema())


def test_4a_schema_21_validates_default_audit():
    assert REPORT_SCHEMA_VERSION == "2.2"
    report = _default_audit()
    payload = json.loads(json.dumps(report, default=str))
    assert payload["schema_version"] == "2.2"
    _validate(payload)


def test_4b_round_trip_audit_json_reload():
    report = _default_audit()
    text = json.dumps(report, default=str)
    reloaded = json.loads(text)
    _validate(reloaded)
    assert reloaded["moju_version"] == moju.__version__


def test_4c_cli_json_matches_schema(tmp_path: Path):
    state = _tiny_state()
    state_path = tmp_path / "state.npz"
    np.savez(state_path, **{k: np.asarray(v) for k, v in state.items()})
    cfg = {
        "state": str(state_path),
        **_engine_kwargs(state),
        "weighted_norms": False,
    }
    cfg_path = tmp_path / "audit.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    from moju.cli import main

    # Capture stdout
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(["audit", str(cfg_path), "--json"])
    assert code == 0
    payload = json.loads(buf.getvalue())
    _validate(payload)
    assert payload["schema_version"] == "2.2"


def test_4e_import_moju_does_not_import_mcp():
    # Fresh interpreter check
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import moju; assert 'mcp' not in sys.modules; "
            "assert 'mcp.server' not in sys.modules; print('ok')",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def test_4d_mcp_smoke_local(tmp_path: Path):
    pytest.importorskip("mcp")
    from moju.mcp_server import _block_outbound_sockets, audit_paths, create_server

    state = _tiny_state()
    state_path = tmp_path / "state.npz"
    np.savez(state_path, **{k: np.asarray(v) for k, v in state.items()})
    cfg = {
        "state": str(state_path),
        **_engine_kwargs(state),
        "weighted_norms": False,
    }
    cfg_path = tmp_path / "audit.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    server = create_server("moju-test")
    assert server is not None
    out = audit_paths(str(cfg_path))
    _validate(out)
    assert out["schema_version"] == "2.2"
    import socket

    with _block_outbound_sockets():
        with pytest.raises(RuntimeError, match="refuses network"):
            socket.socket().connect(("127.0.0.1", 9))
