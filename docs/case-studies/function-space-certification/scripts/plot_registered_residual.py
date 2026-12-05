#!/usr/bin/env python3
"""Publication figure of the recorded Poisson residual.

Dense curves are the saved 65,536-point residual, stored at every 32nd node.
The 64-point series is recomputed with the same method and kept only if its
maxima match the recorded results. This script does not write a new result.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from run_registered_comparison import (
    CERT_ROOT,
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
DATA = json.loads((ROOT / "results" / "registered_comparison.json").read_text())
FIGURES = ROOT / "figures"

SPECTRAL = "#0072B2"
MOJU = "#D55E00"
INTERVAL = "#009E73"


def usual_fields() -> tuple[list[float], list[float], list[float]]:
    recorded_moju = float(DATA["moju"]["usual"]["linf"])
    recorded_exact = float(DATA["exact"]["usual"]["linf"])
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
    nodes = grid_nodes(64)
    values = sample_output(field.enclosure, nodes)
    exact = exact_residual(values, nodes).abs()
    audit = MojuAudit().run(nodes, values, forcing_values(nodes))
    if abs(audit["max_abs"] - recorded_moju) > 1e-12:
        raise SystemExit("64-point Moju residual does not match the recorded maximum")
    if abs(float(exact.max()) - recorded_exact) > 1e-12:
        raise SystemExit("64-point spectral residual does not match the recorded maximum")
    return nodes.tolist(), exact.tolist(), audit["residual"].abs().tolist()


def mark_interval(axis, lower: float, upper: float) -> None:
    axis.axhspan(lower, upper, facecolor=INTERVAL, edgecolor="none", alpha=0.45, zorder=0)
    axis.axhline(lower, color=INTERVAL, lw=0.9, ls=(0, (3, 1.5)), zorder=1)
    axis.axhline(upper, color=INTERVAL, lw=0.9, ls=(0, (3, 1.5)), zorder=1)


def style_axis(axis) -> None:
    axis.tick_params(direction="out", length=3.5, width=0.8)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def main() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.default": "regular",
        }
    )
    lower, upper = (float(value) for value in DATA["certified_interval"])
    profile = DATA["profile"]
    dense_x = profile["x"]
    x64, exact64, moju64 = usual_fields()

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(7.1, 6.2),
        sharex=False,
        gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.28},
    )
    full, peak = axes
    full.plot(dense_x, profile["exact_abs"], color=SPECTRAL, lw=1.4, solid_capstyle="round", zorder=2)
    full.plot(
        dense_x,
        profile["moju_abs"],
        color=MOJU,
        lw=1.15,
        ls=(0, (4, 1.6)),
        solid_capstyle="round",
        zorder=3,
    )
    full.scatter(
        x64,
        exact64,
        s=22,
        color=SPECTRAL,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
    )
    full.scatter(
        x64,
        moju64,
        s=22,
        marker="s",
        color=MOJU,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
    )
    mark_interval(full, lower, upper)
    full.set_xlim(0.0, 1.0)
    full.set_ylim(bottom=0.0)
    full.set_xlabel(r"$x$ (dimensionless)")
    full.set_ylabel(r"$|\rho|$ (dimensionless)")
    full.text(-0.12, 1.04, "(a)", transform=full.transAxes, fontsize=12)
    style_axis(full)

    zoom = [index for index, value in enumerate(dense_x) if 0.16 < value < 0.24]
    start, stop = zoom[0], zoom[-1] + 1
    zx = dense_x[start:stop]
    peak.plot(zx, profile["exact_abs"][start:stop], color=SPECTRAL, lw=1.5, zorder=2)
    peak.plot(
        zx,
        profile["moju_abs"][start:stop],
        color=MOJU,
        lw=1.15,
        ls=(0, (4, 1.6)),
        zorder=3,
    )
    in_window = [(x, ye, ym) for x, ye, ym in zip(x64, exact64, moju64) if 0.16 < x < 0.24]
    peak.scatter(
        [item[0] for item in in_window],
        [item[1] for item in in_window],
        s=36,
        color=SPECTRAL,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
    )
    peak.scatter(
        [item[0] for item in in_window],
        [item[2] for item in in_window],
        s=36,
        marker="s",
        color=MOJU,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
    )
    mark_interval(peak, lower, upper)
    peak.set_xlim(0.16, 0.24)
    peak.set_ylim(0.1094, 0.11055)
    peak.set_xlabel(r"$x$ (dimensionless)")
    peak.set_ylabel(r"$|\rho|$ (dimensionless)")
    peak.text(-0.12, 1.04, "(b)", transform=peak.transAxes, fontsize=12)
    style_axis(peak)

    handles = [
        Line2D([0], [0], color=SPECTRAL, lw=1.5, label=r"Spectral reference, $N = 65\,536$"),
        Line2D([0], [0], color=MOJU, lw=1.3, ls=(0, (4, 1.6)), label=r"Moju, $N = 65\,536$"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=SPECTRAL,
            markeredgecolor="white",
            markersize=6,
            label=r"Spectral reference, $N = 64$",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=MOJU,
            markeredgecolor="white",
            markersize=6,
            label=r"Moju, $N = 64$",
        ),
        Patch(facecolor=INTERVAL, edgecolor=INTERVAL, alpha=0.45, label=r"Certified $L^\infty$ interval"),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.52, 0.005),
        columnspacing=1.2,
        handlelength=2.6,
        borderaxespad=0.0,
    )
    figure.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.20, hspace=0.42)

    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = FIGURES / "residual_field"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(stem.with_suffix(".pdf"))
    print(stem.with_suffix(".svg"))
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
