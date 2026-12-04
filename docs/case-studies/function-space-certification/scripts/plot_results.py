#!/usr/bin/env python3
"""Figures named in PLAN.md, drawn from results/comparison.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "results" / "comparison.json").read_text())
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

BOUND = DATA["reproduction"]["numbers"]["linf_upper"]


def residual_profile() -> None:
    dense = DATA["profiles"]["dense"]
    native = DATA["profiles"]["native"]
    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    axis.plot(dense["x"], dense["abs_layer"], color="#1f4e79", lw=1.4, label="Dense grid, layer derivative")
    axis.plot(dense["x"], dense["abs_fd"], color="#c47b2b", lw=1.0, alpha=0.85, label="Dense grid, Moju finite difference")
    axis.scatter(
        native["x"],
        native["abs_layer"],
        s=18,
        color="#1f4e79",
        zorder=3,
        label="Native 64 nodes, layer derivative",
    )
    axis.axhline(BOUND, color="#9b2226", ls="--", lw=1.2, label=f"Certified L∞ upper ({BOUND:.3e})")
    axis.set_xlim(0, 1)
    axis.set_xlabel("x")
    axis.set_ylabel("|Poisson residual|")
    axis.set_title("Centre forcing a0(x) = sin(2πx) + 0.5 cos(4πx)")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "residual_profile_centre.png", dpi=160)
    plt.close(figure)


def resolution_consistency() -> None:
    rows = DATA["resolution"]
    grids = [row["grid"] for row in rows]
    peaks = [row["worst_abs"] for row in rows]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(grids, peaks, marker="o", color="#1f4e79")
    for row in rows:
        axis.annotate(
            row["tier"].replace(" Admissibility", ""),
            (row["grid"], row["worst_abs"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axis.set_xticks(grids)
    axis.set_xlabel("Grid size N")
    axis.set_ylabel("Worst |residual| on the grid (Moju finite difference)")
    axis.set_title("Resolution sweep of the discrete FNO on a0")
    figure.tight_layout()
    figure.savefig(FIGURES / "resolution_consistency.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    residual_profile()
    resolution_consistency()
    print(f"wrote {FIGURES}")
