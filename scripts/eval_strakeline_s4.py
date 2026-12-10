#!/usr/bin/env python3
"""Evaluate Strakeline S4 on primary + confirmation fixture IDs."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

spec = importlib.util.spec_from_file_location("s4", ROOT / "tests" / "test_reference_registry_s4.py")
stub = types.ModuleType("pytest")
stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f))
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

PLAN_SHA = "c339b703facae5ce16fb046b9ab76909415e2119"
SETS = {"primary": T.PRIMARY, "confirmation": T.CONFIRMATION}


def main():
    started = datetime.now(timezone.utc).isoformat()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    metrics = {
        "run_manifest": {
            "code_sha_at_start": code_sha,
            "plan_sha": PLAN_SHA,
            "started_utc": started,
            "fixture_sets": {"primary": "2901-2915", "confirmation": "2916-2930"},
        },
        "sets": {},
    }
    for name, ids in SETS.items():
        out = T.evaluate_set(ids)
        metrics["sets"][name] = {
            "ids": [ids[0], ids[-1]],
            "n": out["n"],
            "rates": out["rates"],
            "criteria": out["criteria"],
            "pass": out["pass"],
        }
        print(name, out["pass"], out["criteria"], flush=True)
    metrics["go_no_go"] = "SHIP" if all(metrics["sets"][n]["pass"] for n in SETS) else "DROP"
    metrics["run_manifest"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metrics["run_manifest"]["code_sha"] = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    )
    outp = ROOT / "docs/design/_item_s4_metrics.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"go_no_go": metrics["go_no_go"]}, indent=2))


if __name__ == "__main__":
    main()
