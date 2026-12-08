#!/usr/bin/env python3
"""Freeze FD truncation+roundoff constants for implied-ν allowances (before Moju results)."""

from __future__ import annotations

import math

import numpy as np

from common import (
    BURGERS_LENGTHS,
    BURGERS_MOJU_GRIDS,
    BURGERS_TIME_HORIZON,
    BURGERS_VISCOSITY,
    RESULTS,
    write_json_allowing_null,
)
import torch

from lean_no.function_space.analytic import Series
from lean_no.reference import cole_hopf_reference

INTERIOR_W2 = 16.0 / 3.0
ENDPOINT_W2 = 160.0 / 3.0
INTERIOR_W1 = 1.5
ENDPOINT_W1 = 3.0
EPS = 2.0**-52
TRUNC2_COEF = 1.0 / 90.0
TRUNC1_COEF = 1.0 / 30.0


def spectral_derivs(u: np.ndarray, length: float, order: int) -> np.ndarray:
    n = u.shape[-1]
    k = 2 * math.pi * np.fft.rfftfreq(n, d=length / n)
    spec = np.fft.rfft(u, axis=-1)
    amp = np.abs(spec) / max(n, 1)
    # Relative cutoff against the largest retained amplitude (noise control).
    floor = 1e-10 * float(np.max(amp)) if amp.size else 0.0
    spec = np.where(amp <= max(floor, 1e-14), 0.0, spec)
    return np.fft.irfft(spec * ((1j * k) ** order), n=n, axis=-1)


def cole_hopf_field(nx: int, nt: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(nx, dtype=np.float64) / nx
    if nt == 17:
        t = np.arange(nt, dtype=np.float64) / 16.0
    else:
        t = np.linspace(0.0, BURGERS_TIME_HORIZON, nt, dtype=np.float64)
    t = np.clip(t, 0.0, BURGERS_LENGTHS[1] * (1.0 - 1e-12))
    # IC: sin(2πx) + 0.5 cos(4πx) as an exact Fourier series on an even grid.
    samples = torch.tensor(
        np.sin(2 * math.pi * x) + 0.5 * np.cos(4 * math.pi * x),
        dtype=torch.float64,
    )
    initial = Series.from_samples(samples)
    fields = cole_hopf_reference(initial, t.tolist(), nx, viscosity=BURGERS_VISCOSITY)
    u = np.stack([np.asarray(f, dtype=np.float64) for f in fields], axis=0)
    return x, t, u


def norms_from_field(u: np.ndarray) -> dict:
    ux = spectral_derivs(u, BURGERS_LENGTHS[0], 1)
    uxx = spectral_derivs(u, BURGERS_LENGTHS[0], 2)
    u5 = spectral_derivs(u, BURGERS_LENGTHS[0], 5)
    u6 = spectral_derivs(u, BURGERS_LENGTHS[0], 6)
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


def nu_allowance(norms: dict, nx: int, nt: int):
    hx = 1.0 / nx
    ht = BURGERS_LENGTHS[1] / nt
    e_ux = TRUNC1_COEF * (hx**4) * norms["u5x_inf"] + ENDPOINT_W1 * (hx**-1) * EPS * norms["u_inf"]
    e_ut = TRUNC1_COEF * (ht**4) * norms["u5t_inf"] + ENDPOINT_W1 * (ht**-1) * EPS * norms["u_inf"]
    e_uxx = TRUNC2_COEF * (hx**4) * norms["u6x_inf"] + ENDPOINT_W2 * (hx**-2) * EPS * norms["u_inf"]
    e_n = e_ut + norms["u_inf"] * e_ux
    d = max(norms["uxx_inf"] / 10.0, 1e-3)
    n = max(norms["ut_inf"] + norms["u_inf"] * norms["ux_inf"], 1e-3)
    if d <= e_uxx:
        return None
    return float((e_n * d + e_uxx * n) / (d - e_uxx) ** 2)


def main() -> None:
    # Fine Cole–Hopf reference (coarse grids fail the potential positivity check).
    # Large ‖u^{(6)}‖ is physical for ν=0.01 Burgers; coarse-grid allowances may be null.
    _, _, u = cole_hopf_field(1024, 256)
    norms = norms_from_field(u)
    nu_allowance_map = {
        f"{nx}x{nt}": nu_allowance(norms, nx, nt) for nx, nt in BURGERS_MOJU_GRIDS
    }
    payload = {
        "stage": "allowance_freeze",
        "source": "cole_hopf_reference of sin(2πx)+0.5 cos(4πx) at ν=0.01",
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
            "spectral_relative_floor": 1e-10,
        },
        "nu_allowance": nu_allowance_map,
        "note": (
            "Constants frozen before Moju implied-ν interpretation. "
            "Cole–Hopf on 1024×256 supplies derivative norms; null allowance means "
            "quotient propagation is uncontrolled at that spacing."
        ),
    }
    write_json_allowing_null(RESULTS / "allowances.json", payload)
    import json

    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
