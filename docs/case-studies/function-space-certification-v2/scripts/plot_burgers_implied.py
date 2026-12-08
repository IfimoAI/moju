#!/usr/bin/env python3
"""Publication figure: Moju implied ν vs certified bands (real results only)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import FIGURES, RESULTS

MOJU = "#D55E00"
CERT = "#0072B2"
MASK = "#999999"


def main() -> None:
    data = json.loads((RESULTS / "burgers_implied.json").read_text())
    # Prefer 256x128 for the space–time figure (allowance controlled, manageable size).
    grid = next(g for g in data["grids"] if g["nx"] == 256 and g["nt"] == 128)
    x = np.asarray(grid["x"])
    t = np.asarray(grid["t"])
    # Subsampled fields in JSON are already reduced; rebuild extent from stored arrays.
    nu_m = np.asarray(grid["nu_moju"], dtype=float)
    nu_lo = np.asarray(grid["nu_cert_lower"], dtype=float)
    nu_hi = np.asarray(grid["nu_cert_upper"], dtype=float)
    ident = np.asarray(grid["identifiable_mask"], dtype=float)
    # Align coordinate axes to subsampled array shape.
    nt, nx = nu_m.shape
    t_plot = np.linspace(t[0], t[-1], nt)
    x_plot = np.linspace(x[0], x[-1], nx)

    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)

    # (a) Moju ν̃
    ax = axes[0]
    m = np.ma.array(nu_m, mask=~np.isfinite(nu_m) | (ident < 0.5))
    im0 = ax.pcolormesh(x_plot, t_plot, m, shading="auto", cmap="magma", vmin=0.0, vmax=0.05)
    ax.set_title("(a) Moju implied ν")
    ax.set_xlabel("x (dimensionless)")
    ax.set_ylabel("t (dimensionless)")
    figure.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)

    # (b) certified interval width (finite only)
    ax = axes[1]
    width = nu_hi - nu_lo
    w = np.ma.array(width, mask=~np.isfinite(width))
    im1 = ax.pcolormesh(x_plot, t_plot, w, shading="auto", cmap="viridis")
    ax.set_title("(b) Certified interval width")
    ax.set_xlabel("x (dimensionless)")
    ax.set_ylabel("t (dimensionless)")
    figure.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    # (c) identifiability mask
    ax = axes[2]
    ax.pcolormesh(x_plot, t_plot, ident, shading="auto", cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("(c) Moju identifiable mask")
    ax.set_xlabel("x (dimensionless)")
    ax.set_ylabel("t (dimensionless)")

    handles = [
        Patch(facecolor=MOJU, label=r"Moju $\tilde\nu$ (identifiable)"),
        Patch(facecolor=CERT, label="Certified interval width"),
        Patch(facecolor=MASK, label="Not identifiable"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))

    stem = FIGURES / "burgers_implied_nu"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(stem.with_suffix(".pdf"))
    print(stem.with_suffix(".svg"))
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
