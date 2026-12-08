#!/usr/bin/env python3
"""Secondary Poisson residual foundation (grids ≤ 1024)."""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import torch

jax.config.update("jax_enable_x64", True)

from common import (
    CERT_ROOT,
    POISSON_SHA,
    RESULTS,
    forcing_1d,
    require_sha,
    write_json,
)
from lean_no.certify import certify
from lean_no.domain import FourierGrid
from lean_no.methods import Method
from lean_no.models import load_fno
from moju.monitor.auditor import ResidualEngine, audit
from moju.monitor.path_b_derivatives import PathBGridConfig


def midpoint(form) -> torch.Tensor:
    if hasattr(form, "actual"):
        interval = form.actual
        lower, upper = interval.lower, interval.upper
    else:
        lower, upper = form.lower, form.upper
    return ((lower + upper) / 2).detach().real.cpu().reshape(-1)


def sample_output(enclosure, x: torch.Tensor, batch: int = 8192) -> torch.Tensor:
    parts = []
    for start in range(0, int(x.numel()), batch):
        chunk = x[start : start + batch].reshape(-1, 1)
        forms = enclosure.enclose(chunk, torch.zeros_like(chunk), values_only=True)
        parts.append(midpoint(forms[0]))
    return torch.cat(parts)


def spectral_second(values: torch.Tensor) -> torch.Tensor:
    count = int(values.numel())
    spectrum = torch.fft.rfft(values)
    amplitude = spectrum.abs() / count
    kept = spectrum.clone()
    kept[amplitude <= 1e-12] = 0
    wavenumber = 2 * math.pi * torch.arange(kept.numel(), dtype=torch.float64)
    return torch.fft.irfft(kept * (1j * wavenumber) ** 2, n=count)


def moju_run(x: torch.Tensor, phi: torch.Tensor, source: torch.Tensor, closure: str):
    engine = ResidualEngine(
        constants={"epsilon": 1.0},
        laws=[{"name": "poisson_equation"}],
        law_implied_audits=True,
    )
    grid = PathBGridConfig(
        spatial_dimension=1,
        fd_order=4,
        periodic=False,
        diff_method="fd",
        boundary_closure=closure,
    )
    state = {
        "x": jnp.asarray(x.numpy(), dtype=jnp.float64),
        "phi": jnp.asarray(phi.numpy(), dtype=jnp.float64),
        "source": jnp.asarray(source.numpy(), dtype=jnp.float64),
    }
    residuals = engine.compute_residuals(
        state,
        run_mode="training",
        auto_path_b_derivatives=grid,
        fill_law_fd=True,
        weighted_norms=False,
        log_to_python=True,
    )
    report = audit(engine.log, last_residual_dict=residuals)
    rho = torch.tensor(np.asarray(residuals["laws"]["poisson_equation"]), dtype=torch.float64).reshape(-1)
    return rho, report


def main() -> None:
    require_sha(CERT_ROOT / "models/poisson_1d/solution.pt", POISSON_SHA)
    cert = json.loads((RESULTS / "poisson_residual.json").read_text())
    lower, upper = cert["residual_linf_interval"]
    l2_upper = cert["residual_l2_upper"]
    model = load_fno(str(CERT_ROOT / "models/poisson_1d/solution.pt"), device=torch.device("cpu"))
    field = certify(
        model=model.requires_grad_(False),
        grid=FourierGrid((2**16,), dtype=torch.float64),
        inputs=forcing_1d,
        moment_order=16,
        derivatives=2,
        method=Method("ibp", "gaussian"),
    )
    grids = []
    for n in (64, 256, 1024):
        x = torch.arange(n, dtype=torch.float64) / n
        phi = sample_output(field.enclosure, x)
        source = forcing_1d(x)
        rho_exact = spectral_second(phi) + source
        linf_exact = float(rho_exact.abs().max())
        l2_exact = float(torch.sqrt(torch.mean(rho_exact**2)))
        rho_m, report = moju_run(x, phi, source, "matching")
        linf_m = float(rho_m.abs().max())
        l2_m = float(torch.sqrt(torch.mean(rho_m**2)))
        grids.append(
            {
                "n": n,
                "exact_linf": linf_exact,
                "exact_l2": l2_exact,
                "exact_linf_inside": lower <= linf_exact <= upper,
                "exact_l2_ok": l2_exact <= l2_upper,
                "moju_linf": linf_m,
                "moju_l2": l2_m,
                "moju_linf_distance_below_interval": max(0.0, lower - linf_m),
                "overall_admissibility_level": report.get("overall_admissibility_level"),
                "overall_admissibility_score": report.get("overall_admissibility_score"),
            }
        )
    payload = {
        "stage": "poisson_foundation",
        "certified_interval": [lower, upper],
        "certified_l2_upper": l2_upper,
        "point_quadrature": 2**16,
        "deviation": "Point values use certify() at 2^16 for speed; residual certificate is 2^25.",
        "grids": grids,
    }
    write_json(RESULTS / "poisson_foundation.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
