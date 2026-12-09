"""Moju command-line interface (stdlib only; no new core dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_state(path: Path) -> Dict[str, Any]:
    """Load a state dict from ``.json`` or ``.npz`` (NumPy)."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = _load_json(path)
        if not isinstance(raw, Mapping):
            raise SystemExit(f"state JSON must be an object: {path}")
        return {str(k): v for k, v in raw.items()}
    if suffix == ".npz":
        import numpy as np

        data = np.load(path, allow_pickle=False)
        return {k: data[k] for k in data.files}
    raise SystemExit(f"unsupported state file type (use .json or .npz): {path}")


def _build_engine(cfg: Mapping[str, Any]):
    from moju.monitor import ResidualEngine

    kwargs: Dict[str, Any] = {}
    for key in (
        "laws",
        "groups",
        "constitutive_audit",
        "constants",
        "law_implied_audits",
        "implied_error_estimates",
        "default_coord_dimension",
    ):
        if key in cfg:
            kwargs[key] = cfg[key]
    # Pass through nested engine block if present
    if isinstance(cfg.get("engine"), Mapping):
        kwargs.update(dict(cfg["engine"]))
    return ResidualEngine(**kwargs)


def run_audit_from_config(config_path: Path, *, as_json: bool = False) -> int:
    """Run an audit from a JSON config file. Returns process exit code."""
    cfg = _load_json(config_path)
    if not isinstance(cfg, MutableMapping):
        raise SystemExit("config must be a JSON object")

    state_path = cfg.get("state") or cfg.get("state_path")
    if not state_path:
        raise SystemExit("config must include 'state' or 'state_path' (file path)")
    state_file = Path(str(state_path)).expanduser()
    if not state_file.is_file():
        raise SystemExit(f"state file not found: {state_file}")
    # Paths must be explicit; refuse directory traversal tricks silently by resolve
    state = _load_state(state_file.resolve())

    from moju.monitor import audit
    from moju.monitor.types import report_json_schema

    eng = _build_engine(cfg)
    residuals = eng.compute_residuals(state, weighted_norms=bool(cfg.get("weighted_norms", False)))
    report = audit(eng.log, last_residual_dict=residuals)

    # Ensure JSON-serialisable round-trip for agent consumers
    payload = json.loads(json.dumps(report, default=str))

    if as_json:
        # Validate when jsonschema is available (dev/report extra); otherwise emit only
        try:
            import jsonschema

            jsonschema.validate(payload, report_json_schema())
        except ImportError:
            pass
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0

    score = payload.get("overall_admissibility_score")
    level = payload.get("overall_admissibility_level")
    print(f"moju {payload.get('moju_version')}  schema {payload.get('schema_version')}")
    print(f"overall: {level} (score={score})")
    per_cat = payload.get("per_category") or {}
    if per_cat:
        print("categories:")
        for k, v in sorted(per_cat.items()):
            print(f"  {k}: {v}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="moju",
        description="Moju physics admissibility auditing CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Run an audit from a JSON config file")
    audit_p.add_argument("config", type=Path, help="Path to audit config JSON")
    audit_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit schema-valid JSON audit report to stdout",
    )

    args = parser.parse_args(argv)
    if args.command == "audit":
        return run_audit_from_config(args.config, as_json=bool(args.as_json))
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
