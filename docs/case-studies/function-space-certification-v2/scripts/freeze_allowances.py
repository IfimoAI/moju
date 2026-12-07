#!/usr/bin/env python3
"""Freeze FD truncation+roundoff constants for implied-ν allowances (before Moju results)."""

from __future__ import annotations

import math

import numpy as np
import torch

from common import (
    BURGERS_FIELD_RESOLUTION,
    BURGERS_LENGTHS,
    BURGERS_MOJU_GRIDS,
    BURGERS_SHA,
    BURGERS_TIME_HORIZON,
    CERT_ROOT,
    RESULTS,
    burgers_initial,
    require_sha,
    write_json,
)
from lean_no.certify import certify
from lean_no.domain import FourierGrid
from lean_no.methods import Method
from lean_no.models import restore_fno

# Order-4 central second-derivative interior stencil weight sum (index space): 16/3.
# Endpoint Fornberg matching order-4 second-derivative abs-weight sum: 160/3 (from Moju docs / issue #46).
INTERIOR_W2 = 16.0 / 3.0
ENDPOINT_W2 = 160.0 / 3.0
# Order-4 central first-derivative abs weight sum on unit index: (1/12)*(-1+8+8+1)=18/12=1.5
INTERIOR_W1 = 1.5
EPS = 2.0**-52
# Leading truncation for order-4 central second derivative: -(h^4/90) u^{(6)}
TRUNC2_COEF = 1.0 / 90.0
# Order-4 central first derivative leading term involves u^{(5)}; use (h^4/30)|u^{(5)}| bound.
TRUNC1_COEF = 1.0 / 30.0


def spectral_derivs(u: np.ndarray, length: float, order: int) -> np.ndarray:
    n = u.shape[-1]
    k = 2 * math.pi * np.fft.rfftfreq(n, d=length / n)
    spec = np.fft.rfft(u, axis=-1)
    amp = np.abs(spec) / n
    spec = np.where(amp <= 1e-12, 0.0, spec)
    return np.fft.irfft(spec * ((1j * k) ** order), n=n, axis=-1)


def sample_u(field, nx: int, nt: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(nx, dtype=np.float64) / nx
    if nt == 17:
        t = np.arange(nt, dtype=np.float64) / 16.0
    else:
        t = np.linspace(0.0, BURGERS_TIME_HORIZON, nt, dtype=np.float64)
    t = np.clip(t, 0.0, BURGERS_LENGTHS[1] * (1.0 - 1e-12))
    tt, xx = np.meshgrid(t, x, indexing="ij")
    centers = torch.tensor(
        np.stack([xx.reshape(-1) / BURGERS_LENGTHS[0], tt.reshape(-1) / BURGERS_LENGTHS[1]], 1),
        dtype=torch.float64,
    )
    mids = []
    batch = 2048
    for start in range(0, centers.shape[0], batch):
        chunk = centers[start : start + batch]
        form = field.enclosure.enclose(chunk, torch.zeros_like(chunk), orders=((0, 0),))[0]
        interval = form.actual
        mid = 0.5 * (interval.lower + interval.upper)
        mids.append(mid.detach().cpu().numpy().reshape(-1))
    u = np.concatenate(mids).reshape(tt.shape)
    return x, t, u


def norms_from_field(u: np.ndarray) -> dict:
    # u: (nt, nx)
    ux = spectral_derivs(u, BURGERS_LENGTHS[0], 1)
    uxx = spectral_derivs(u, BURGERS_LENGTHS[0], 2)
    u5 = spectral_derivs(u, BURGERS_LENGTHS[0], 5)
    u6 = spectral_derivs(u, BURGERS_LENGTHS[0], 6)
    # time derivatives via rfft on axis 0 with period BURGERS_LENGTHS[1]
    ut = spectral_derivs(u.T, BURGERS_LENGTHS[1], 1).T
    ut5 = spectral_derivs(u.T, BURGERS_LENGTHS[1], 5).T
    return {
        "u_inf": float(np.max(np.abs(u))),
        "ux_inf": float(np.max(np.abs(ux))),
        "ut_inf": float(np.max(np.abs(ut))),
        "uxx_inf": float(np.max(np.abs(uxx))),
        "u5x_inf": float(np.max(np.abs(u5))),
        "u6x_inf": float(np.max(np.abs(u6))),
        "u5t_inf": float(np.max(np.abs(ut5))),
    }


def nu_allowance(norms: dict, nx: int, nt: int) -> float:
    hx = 1.0 / nx
    ht = BURGERS_LENGTHS[1] / nt
    # Derivative absolute-error bounds (interior-dominated; use endpoint weights for safety on 1st/2nd).
    e_ux = TRUNC1_COEF * (hx**4) * norms["u5x_inf"] + ENDPOINT_W1 * (hx**-1) * EPS * norms["u_inf"]
    e_ut = TRUNC1_COEF * (ht**4) * norms["u5t_inf"] + ENDPOINT_W1 * (ht**-1) * EPS * norms["u_inf"]
    e_uxx = TRUNC2_COEF * (hx**4) * norms["u6x_inf"] + ENDPOINT_W2 * (hx**-2) * EPS * norms["u_inf"]
    # e_n for n = u_t + u u_x: |e_ut| + |u| e_ux + |ux| e_u with e_u ~ 0 (sampled midpoints).
    e_n = e_ut + norms["u_inf"] * e_ux + norms["ux_inf"] * 0.0
    # Conservative quotient bound using representative |d| = max(uxx_inf/10, small floor)
    d = max(norms["uxx_inf"] / 10.0, 1e-3)
    n = max(norms["ut_inf"] + norms["u_inf"] * norms["ux_inf"], 1e-3)
    if d <= e_uxx:
        return float("inf")
    return float((e_n * d + e_uxx * n) / (d - e_uxx) ** 2)


# Alias used above
ENDPOINT_W1 = INTERIOR_W1 * 2.0  # conservative stand-in for one-sided first-derivative weights


def main() -> None:
    path = CERT_ROOT / "models/burgers_1d/solution.pt"
    require_sha(path, BURGERS_SHA)
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = restore_fno(checkpoint, device=torch.device("cpu"), dtype=torch.float64)
    print("certifying field for allowance freeze", BURGERS_FIELD_RESOLUTION, flush=True)
    field = certify(
        model=model,
        grid=FourierGrid(BURGERS_FIELD_RESOLUTION, BURGERS_LENGTHS, torch.float64),
        inputs=burgers_initial,
        moment_order=16,
        moment_batch=65536,
        chunk_size=65536,
        derivatives=2,
        method=Method("ibp", "gaussian", strategy="taylor_cell"),
    )
    # Measure norms on the finest Moju grid in the plan.
    x, t, u = sample_u(field, 1024, 256)
    norms = norms_from_field(u)
    nu_allowance_map = {}
    for nx, nt in BURGERS_MOJU_GRIDS:
        nu_allowance_map[f"{nx}x{nt}"] = nu_allowance(norms, nx, nt)
    payload = {
        "stage": "allowance_freeze",
        "field_resolution": list(BURGERS_FIELD_RESOLUTION),
        "norms_grid": "1024x256",
        "norms": norms,
        "stencil": {
            "fd_order": 4,
            "fd_order_time": 4,
            "trunc2_coef": TRUNC2_COEF,
            "trunc1_coef": TRUNC1_COEF,
            "interior_w2": INTERIOR_W2,
            "endpoint_w2": ENDPOINT_W2,
            "interior_w1": INTERIOR_W1,
            "endpoint_w1": ENDPOINT_W1,
            "eps": EPS,
        },
        "nu_allowance": nu_allowance_map,
        "note": (
            "Constants measured from continuum value-enclosure midpoints with spectral "
            "differentiation and amplitude cutoff 1e-12, before Moju implied-ν interpretation."
        ),
    }
    write_json(RESULTS / "allowances.json", payload)
    print(json_dumps_safe(payload), flush=True)


def json_dumps_safe(payload):
    import json

    return json.dumps(payload, indent=2)


if __name__ == "__main__":
    main()
