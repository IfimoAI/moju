#!/usr/bin/env python3
"""Single-panel confusion matrix (1024x256 grid, 10% drift threshold) for sharing.

Same data and definitions as plot_drift_agreement.py; descriptive only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_burgers_implied import FIGURES, load
from plot_drift_agreement import THRESHOLD, agreement, pairs

DEFAULT_OUT = FIGURES / "burgers_implied_nu_drift_confusion.png"


def main(out: Path):
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    m, c = pairs(load()["1024x256"])
    s = agreement(m, c, THRESHOLD)
    mat = np.array([[s["tp"], s["fp"]], [s["fn"], s["tn"]]])
    labels = [["both: drift", "Moju only"], ["certificate only", "both: within 10%"]]

    fig, ax = plt.subplots(figsize=(6.0, 5.4), constrained_layout=True)
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}\n{labels[i][j]}", ha="center", va="center", fontsize=11,
                    color="white" if mat[i, j] > mat.max() * 0.5 else "0.1")
    # cell borders and outer frame
    for k in (-0.5, 0.5, 1.5):
        ax.axhline(k, color="0.25", lw=1.0)
        ax.axvline(k, color="0.25", lw=1.0)
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(1.0)
        side.set_color("0.25")
    ax.set_xticks([0, 1], ["drifts > 10%", "within 10%"])
    ax.set_yticks([0, 1], ["drifts > 10%", "within 10%"])
    ax.set_xlabel("Certified value")
    ax.set_ylabel("Moju estimate")
    ax.set_title(f"10% drift threshold, Cohen's κ = {s['kappa']:.3f}", fontsize=11)
    fig.canvas.draw()
    box = ax.get_position()
    fig.suptitle(
        "Moju vs certified governing viscosity ν (inferred pointwise), laminar Burgers",
        fontsize=12.5,
        x=(box.x0 + box.x1) / 2,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("")
    for ext in (".pdf", ".svg", ".png"):
        path = stem.with_suffix(ext)
        kw = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == ".png":
            kw["dpi"] = 300
        fig.savefig(path, **kw)
        print(path)
    plt.close(fig)
    print(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out",
        nargs="?",
        default=str(DEFAULT_OUT),
        help=f"output PNG path (default: {DEFAULT_OUT}); also writes .pdf and .svg alongside",
    )
    args = parser.parse_args()
    main(Path(args.out))
