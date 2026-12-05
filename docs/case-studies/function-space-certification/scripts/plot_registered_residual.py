#!/usr/bin/env python3
"""Draw the recorded residual field. Does not recompute or replace results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from run_registered_comparison import (
    LINF_LOWER,
    LINF_UPPER,
    MojuAudit,
    certify,
    exact_residual,
    forcing_values,
    FourierGrid,
    Method,
    grid_nodes,
    load_fno,
    sample_output,
)

ROOT = Path(__file__).resolve().parents[1]
CERT_ROOT = Path(
    "/Users/abiodunolaoye/Documents/Projects/AI/Physics AI/function-space-certification-no"
)
DATA = json.loads((ROOT / "results" / "registered_comparison.json").read_text())
FIGURES = ROOT / "figures"
RECORDED_USUAL_MOJU = 0.10999624086541815
RECORDED_USUAL_EXACT = 0.10997384961171824


def usual_fields() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model = load_fno(
        str(CERT_ROOT / "models/poisson_1d/solution.pt"),
        device=torch.device("cpu"),
        dtype=torch.float64,
    ).requires_grad_(False)
    field = certify(
        model=model,
        grid=FourierGrid((2**25,), dtype=torch.float64),
        inputs=forcing_values,
        moment_order=16,
        derivatives=2,
        method=Method("ibp", "gaussian"),
    )
    x = grid_nodes(64)
    values = sample_output(field.enclosure, x)
    exact = exact_residual(values, x).abs()
    audit = MojuAudit().run(x, values, forcing_values(x))
    if abs(audit["max_abs"] - RECORDED_USUAL_MOJU) > 1e-12:
        raise SystemExit("64-point Moju residual does not match the recorded maximum")
    if abs(float(exact.max()) - RECORDED_USUAL_EXACT) > 1e-12:
        raise SystemExit("64-point spectral residual does not match the recorded maximum")
    return x, exact, audit["residual"].abs()


def main() -> None:
    profile = DATA["profile"]
    x64, exact64, moju64 = usual_fields()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(8.4, 6.4),
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    dense_x = profile["x"]
    axes[0].plot(
        dense_x,
        profile["exact_abs"],
        color="#1f4e79",
        lw=1.3,
        label="Spectral reference, 65,536-point grid",
    )
    axes[0].plot(
        dense_x,
        profile["moju_abs"],
        color="#c47b2b",
        lw=1.0,
        alpha=0.9,
        label="Moju, 65,536-point grid",
    )
    axes[0].scatter(
        x64.tolist(),
        exact64.tolist(),
        s=16,
        color="#1f4e79",
        zorder=3,
        label="Spectral reference, 64-point grid",
    )
    axes[0].scatter(
        x64.tolist(),
        moju64.tolist(),
        s=16,
        marker="s",
        color="#c47b2b",
        zorder=3,
        label="Moju, 64-point grid",
    )
    axes[0].axhspan(
        LINF_LOWER,
        LINF_UPPER,
        color="#9b2226",
        alpha=0.35,
        label="Certified L∞ interval",
    )
    axes[0].set_xlim(0, 1)
    axes[0].set_ylabel("|residual|")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")

    zoom = [(i, x) for i, x in enumerate(dense_x) if 0.16 < x < 0.24]
    start, stop = zoom[0][0], zoom[-1][0] + 1
    zx = [x for _, x in zoom]
    axes[1].plot(zx, profile["exact_abs"][start:stop], color="#1f4e79", lw=1.3, label="Spectral reference")
    axes[1].plot(zx, profile["moju_abs"][start:stop], color="#c47b2b", lw=1.0, label="Moju")
    usual_x = x64.tolist()
    usual_exact = exact64.tolist()
    usual_moju = moju64.tolist()
    axes[1].scatter(
        [x for x in usual_x if 0.16 < x < 0.24],
        [y for x, y in zip(usual_x, usual_exact) if 0.16 < x < 0.24],
        s=28,
        color="#1f4e79",
        zorder=3,
    )
    axes[1].scatter(
        [x for x in usual_x if 0.16 < x < 0.24],
        [y for x, y in zip(usual_x, usual_moju) if 0.16 < x < 0.24],
        s=28,
        marker="s",
        color="#c47b2b",
        zorder=3,
    )
    axes[1].axhspan(LINF_LOWER, LINF_UPPER, color="#9b2226", alpha=0.35)
    axes[1].set_xlim(0.16, 0.24)
    axes[1].set_ylim(0.1095, 0.1106)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("|residual|")
    axes[1].set_title("Peak, with the certified interval at its true width", fontsize=10)
    figure.tight_layout()
    out = FIGURES / "residual_field.png"
    figure.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
