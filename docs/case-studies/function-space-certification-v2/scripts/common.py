#!/usr/bin/env python3
"""Shared paths and anchors for the Moju 2.5.0 certification case study."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CERT_ROOT = Path(
    "/Users/abiodunolaoye/Documents/Projects/AI/Physics AI/function-space-certification-no"
)

# Ensure lean_no.paths.repo_path resolves into the certifier checkout.
os.chdir(CERT_ROOT)
if str(CERT_ROOT) not in sys.path:
    sys.path.insert(0, str(CERT_ROOT))

POISSON_SHA = "8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6"
HELMHOLTZ_SHA = "8d5b1d63b6d6b72f90b9e3f967236093077799f2ac0fd86ba397a85358ea41b1"
BURGERS_SHA = "9cae654da9f939836d5848dd4b898e161602fe4ed3bb67335d2d769d11061e58"
CERT_COMMIT = "37e934e27391857f101d8ea3e202fd6576a08db9"

BURGERS_VISCOSITY = 0.01
BURGERS_LENGTHS = (1.0, 17.0 / 16.0)
BURGERS_TIME_HORIZON = 1.0
# Feasible CPU derivative-field resolution (paper residual uses (16384, 4096)).
# Timed locally: (16, 8) ~85 s, (64, 32) ~6 min. (64, 32) is the study default.
BURGERS_FIELD_RESOLUTION = (64, 32)
BURGERS_MOJU_GRIDS = (
    (16, 17),
    (64, 64),
    (256, 128),
    (1024, 256),
)

HELMHOLTZ_KAPPA = math.sqrt((8 * math.pi) ** 2 - 0.02)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def write_json_allowing_null(path: Path, payload: dict) -> None:
    """Like write_json, but replace non-finite floats with null."""

    def _clean(obj):
        if isinstance(obj, float):
            if obj != obj or obj in (float("inf"), float("-inf")):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n")


def forcing_1d(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.5 * torch.cos(4 * math.pi * x)


def burgers_initial(x: torch.Tensor) -> torch.Tensor:
    return forcing_1d(x)


def require_sha(path: Path, expected: str) -> str:
    from lean_no.runtime import digest

    got = digest(path)
    if got != expected:
        raise SystemExit(f"checkpoint SHA-256 mismatch for {path}: {got} != {expected}")
    return got
