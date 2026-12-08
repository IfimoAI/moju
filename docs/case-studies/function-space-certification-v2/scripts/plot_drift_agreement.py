#!/usr/bin/env python3
"""Do Moju and the certificate flag the same points as drifting from the declared viscosity?

Descriptive analysis of the recorded results (results/burgers_implied.json); no rule,
allowance or recorded value changes. A point "drifts" when |nu - nu_declared| / nu_declared
exceeds a threshold. Only points Moju marks identifiable are compared (Moju gives no
value elsewhere). Fine grids use the stored subsample (at most 128 x 128).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_burgers_implied import FIGURES, RESULTS, load, save, style

NU = 0.01
THRESHOLD = 0.1  # 10% drift, used for the confusion matrix
SWEEP = np.logspace(-3, 1, 41)  # 0.1% .. 1000%
GRIDS = {"256x128": "#0072B2", "1024x256": "#D55E00"}


def pairs(g):
    ok = g["ident"] & g["finite"] & np.isfinite(g["nu_m"])
    return (g["nu_m"][ok] - NU) / NU, (g["mid"][ok] - NU) / NU


def agreement(m, c, th):
    a, b = np.abs(m) > th, np.abs(c) > th
    n = a.size
    tp, tn = int((a & b).sum()), int((~a & ~b).sum())
    fp, fn = int((a & ~b).sum()), int((~a & b).sum())
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, agreement=po, kappa=kappa, n=n)


def main():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    d = load()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [0.85, 1.15]})

    m, c = pairs(d["1024x256"])
    s = agreement(m, c, THRESHOLD)
    # rows: Moju (drifts, within); columns: certified (drifts, within)
    mat = np.array([[s["tp"], s["fp"]], [s["fn"], s["tn"]]])
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.15)
    labels = [["both: drifts", "Moju only"], ["certificate only", "both: within 10%"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    fontsize=9.5, color="white" if mat[i, j] > mat.max() * 0.5 else "0.1")
    ax.set_xticks([0, 1], ["drifts > 10%", "within 10%"])
    ax.set_yticks([0, 1], ["drifts > 10%", "within 10%"])
    ax.set_xlabel("Certified value")
    ax.set_ylabel("Moju estimate")
    ax.set_title(f"(a) Agreement at a 10% drift threshold\n{s['agreement']*100:.1f}% of {s['n']:,} points agree "
                 f"(Cohen's κ = {s['kappa']:.3f})", fontsize=10.5, loc="left")
    for side in ax.spines.values():
        side.set_visible(False)

    summary = {}
    kmin = 1.0
    for key, colour in GRIDS.items():
        m, c = pairs(d[key])
        k = [agreement(m, c, th)["kappa"] for th in SWEEP]
        bx.semilogx(SWEEP * 100, k, color=colour, lw=1.6, label=f"{key} grid")
        kmin = min(kmin, float(np.nanmin(k)))
        summary[key] = {
            "n_points": int(m.size),
            "spearman_like_rank_corr": float(np.corrcoef(np.argsort(np.argsort(m)),
                                                         np.argsort(np.argsort(c)))[0, 1]),
            "same_direction_fraction": float(np.mean(np.sign(m) == np.sign(c))),
            "at_10pct": agreement(m, c, THRESHOLD),
            "at_100pct": agreement(m, c, 1.0),
        }
    bx.axvline(THRESHOLD * 100, color="0.5", lw=0.8, ls=":")
    bx.set_ylim(np.floor(kmin * 20) / 20, 1.005)
    bx.set_xlabel("drift threshold, |ν − ν$_{declared}$| / ν$_{declared}$ (%)")
    bx.set_ylabel("Cohen's κ (1 = perfect agreement)")
    bx.set_title("(b) Agreement across all thresholds", fontsize=10.5, loc="left")
    bx.legend(loc="lower right", frameon=False)
    style(bx)

    fig.suptitle("Moju vs certified implied viscosity, 1D Burgers FNO",
                 fontsize=11.5, fontweight="bold")
    save(fig, "burgers_implied_nu_drift_agreement")
    (RESULTS / "drift_agreement_descriptives.json").write_text(json.dumps(
        {"note": "Descriptive only; does not change PLAN rules or recorded results.",
         "declared_nu": NU, "threshold_confusion": THRESHOLD, "grids": summary}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
