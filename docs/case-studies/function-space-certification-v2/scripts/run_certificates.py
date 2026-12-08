#!/usr/bin/env python3
"""Certify the Burgers DerivativeField used for implied-ν intervals."""

from __future__ import annotations

import argparse
import json
import time

import torch

from common import (
    BURGERS_FIELD_RESOLUTION,
    BURGERS_LENGTHS,
    BURGERS_SHA,
    BURGERS_TIME_HORIZON,
    BURGERS_VISCOSITY,
    CERT_COMMIT,
    CERT_ROOT,
    RESULTS,
    burgers_initial,
    require_sha,
    write_json,
)

from lean_no.certify import certify
from lean_no.domain import FourierGrid
from lean_no.methods import Method
from lean_no.models import pick_device, restore_fno
from lean_no.runtime import Timer


def _device() -> torch.device:
    device = pick_device()
    return torch.device("cpu") if device.type == "mps" else device


def burgers_derivative_field() -> dict:
    """Certify a Burgers DerivativeField for pointwise ν intervals (not the paper residual grid)."""
    path = CERT_ROOT / "models/burgers_1d/solution.pt"
    require_sha(path, BURGERS_SHA)
    device = _device()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("solution_ansatz") != "direct_fno":
        raise SystemExit("Burgers solution ansatz mismatch")
    if checkpoint["data"]["viscosity"] != BURGERS_VISCOSITY:
        raise SystemExit("Burgers viscosity mismatch")
    model = restore_fno(checkpoint, device=device, dtype=torch.float64)
    resolution = BURGERS_FIELD_RESOLUTION
    t0 = time.time()
    with Timer(device) as timing:
        field = certify(
            model=model,
            grid=FourierGrid(resolution, BURGERS_LENGTHS, torch.float64),
            inputs=burgers_initial,
            moment_order=16,
            moment_batch=65536,
            chunk_size=65536,
            derivatives=2,
            method=Method("ibp", "gaussian", strategy="taylor_cell"),
        )
    # Persist a small probe so later stages can rebuild the field identically.
    centers = torch.tensor(
        [[0.25, 0.5 / BURGERS_LENGTHS[1]], [0.5, 0.25 / BURGERS_LENGTHS[1]]],
        dtype=torch.float64,
    )
    half = torch.zeros_like(centers)
    orders = ((0, 0), (1, 0), (0, 1), (2, 0))
    jets = field.enclosure.enclose(centers, half, orders=orders)
    probe = []
    for order, form in zip(orders, jets):
        interval = form.actual
        probe.append(
            {
                "order": list(order),
                "lower": interval.lower.detach().cpu().reshape(-1).tolist(),
                "upper": interval.upper.detach().cpu().reshape(-1).tolist(),
            }
        )
    summary = {
        "case": "burgers_1d_derivative_field",
        "checkpoint": "models/burgers_1d/solution.pt",
        "checkpoint_sha256": BURGERS_SHA,
        "cert_commit": CERT_COMMIT,
        "resolution": list(resolution),
        "lengths": list(BURGERS_LENGTHS),
        "time_horizon": BURGERS_TIME_HORIZON,
        "viscosity": BURGERS_VISCOSITY,
        "method": ["ibp", "gaussian", "taylor_cell"],
        "moment_order": 16,
        "derivatives": [list(item) for item in field.derivatives],
        "roundoff_enclosed": False,
        "seconds": timing.seconds,
        "wall_seconds": time.time() - t0,
        "peak_gib": timing.peak_bytes / 2**30,
        "deviation": (
            "Derivative field certified at resolution "
            f"{resolution} for pointwise implied-ν enclosures. "
            "The paper residual script uses (16384, 4096); that residual "
            "certificate is attempted separately under the four-hour CPU budget."
        ),
        "probe_points_unit_cube": centers.tolist(),
        "probe": probe,
    }
    write_json(RESULTS / "burgers_derivative_field.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("burgers-field",), nargs="?", default="burgers-field")
    args = parser.parse_args()
    if args.case != "burgers-field":
        raise SystemExit(f"unsupported case: {args.case}")
    print(json.dumps(burgers_derivative_field(), indent=2), flush=True)


if __name__ == "__main__":
    main()
