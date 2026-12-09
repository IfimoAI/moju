"""
Optional MCP server for Moju audits (``moju[mcp]``).

Hard constraints (2.7.0 plan §4):
- read-only audit tools;
- only **explicit file paths** supplied by the client;
- no outbound network calls from tool handlers;
- no code execution beyond Moju's own audit stack;
- no credential / env-file reading.
"""

from __future__ import annotations

import contextlib
import socket
from pathlib import Path
from typing import Any, Dict, Iterator


@contextlib.contextmanager
def _block_outbound_sockets() -> Iterator[None]:
    """Temporarily refuse new outbound TCP connects (tool-handler scope only)."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _blocked(self, *args, **kwargs):  # pragma: no cover
        raise RuntimeError("moju MCP server refuses network connections")

    socket.socket.connect = _blocked  # type: ignore[method-assign]
    socket.socket.connect_ex = _blocked  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = real_connect_ex  # type: ignore[method-assign]


def audit_paths(config_path: str, *, as_json: bool = True) -> Dict[str, Any]:
    """
    Run ``moju audit`` on an explicit config file path.

    The config must reference a state file path; both paths must exist as files.
    """
    from moju.cli import _load_json, run_audit_from_config
    import io
    import json
    import sys

    cfg_p = Path(config_path).expanduser().resolve()
    if not cfg_p.is_file():
        raise FileNotFoundError(f"config path is not a file: {cfg_p}")
    cfg = _load_json(cfg_p)
    state_path = cfg.get("state") or cfg.get("state_path")
    if not state_path:
        raise ValueError("config must include 'state' or 'state_path'")
    st = Path(str(state_path)).expanduser().resolve()
    if not st.is_file():
        raise FileNotFoundError(f"state path is not a file: {st}")

    buf = io.StringIO()
    old = sys.stdout
    with _block_outbound_sockets():
        try:
            sys.stdout = buf
            code = run_audit_from_config(cfg_p, as_json=True)
        finally:
            sys.stdout = old
    if code != 0:
        raise RuntimeError(f"audit failed with exit code {code}")
    return json.loads(buf.getvalue())


def create_server(name: str = "moju"):
    """
    Build an MCP server exposing Moju audit tools.

    Requires the optional ``mcp`` package (``pip install 'moju[mcp]'``).
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "moju MCP server requires the mcp package. Install with: pip install 'moju[mcp]'"
        ) from err

    mcp = FastMCP(name)

    @mcp.tool()
    def moju_audit(config_path: str) -> dict:
        """Run a Moju audit from an explicit JSON config file path. Read-only."""
        return audit_paths(config_path, as_json=True)

    @mcp.tool()
    def moju_schema_version() -> dict:
        """Return the Moju package and audit report schema versions."""
        import moju
        from moju.monitor.types import REPORT_SCHEMA_VERSION

        return {"moju_version": moju.__version__, "schema_version": REPORT_SCHEMA_VERSION}

    return mcp


def main() -> None:
    """Entry point: ``python -m moju.mcp_server`` or console script ``moju-mcp``."""
    server = create_server()
    server.run()


if __name__ == "__main__":
    main()
