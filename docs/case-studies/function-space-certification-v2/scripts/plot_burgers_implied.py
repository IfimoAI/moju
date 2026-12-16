#!/usr/bin/env python3
"""Publication figures for the Burgers governing-viscosity cross-check (real results only).

Reads results/burgers_implied.json (recorded by run_burgers_implied.py) and draws:
  burgers_implied_nu                 Fig. 1: maps of relative deviation from the declared nu
  burgers_implied_nu_accuracy        Fig. 2: Moju vs certified governing viscosity ν
  burgers_implied_nu_identifiability Fig. 3: certified interval width at identifiable vs over-cautious points
Fields for the two finest grids are stored subsampled (at most 128 x 128 per axis); the
figures use the stored points only and say so in their captions. Nothing here changes a
recorded result, rule or allowance.

Figure wording: governing viscosity ν (inferred pointwise); Burgers cases marked laminar.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NU = 0.01
GREY = "#d9d9d9"
GRID_COLOURS = {"16x17": "#999999", "64x64": "#E69F00", "256x128": "#0072B2", "1024x256": "#D55E00"}


def load():
    data = json.loads((RESULTS / "burgers_implied.json").read_text())
    out = {}
    for g in data["grids"]:
        key = f"{g['nx']}x{g['nt']}"
        nu_m = np.asarray(g["nu_moju"], float)
        lo = np.asarray(g["nu_cert_lower"], float)
        hi = np.asarray(g["nu_cert_upper"], float)
        ident = np.asarray(g["identifiable_mask"]) > 0
        nt_s, nx_s = nu_m.shape
        x = np.asarray(g["x"], float)
        t = np.asarray(g["t"], float)
        sx = max(1, int(np.ceil(len(x) / 128)))
        st = max(1, int(np.ceil(len(t) / 128)))
        x, t = x[::sx][:nx_s], t[::st][:nt_s]
        mid = 0.5 * (lo + hi)
        finite = np.isfinite(lo) & np.isfinite(hi)
        out[key] = dict(nu_m=nu_m, lo=lo, hi=hi, mid=mid, ident=ident, finite=finite,
                        x=x, t=t, sub=(sx, st), grid=g)
    return out


def style(ax):
    ax.tick_params(direction="out", length=3.5, width=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def rel_dev(nu):
    return (nu - NU) / NU


def fig_maps(d):
    g = d["1024x256"]
    norm = SymLogNorm(linthresh=0.01, linscale=0.6, vmin=-100, vmax=100, base=10)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(GREY)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True, constrained_layout=True)
    moju = np.ma.array(rel_dev(g["nu_m"]), mask=~(g["ident"] & np.isfinite(g["nu_m"])))
    cert = np.ma.array(rel_dev(g["mid"]), mask=~g["finite"])
    for ax, field, title in ((axes[0], moju, "(a) Moju estimate"),
                             (axes[1], cert, "(b) Certified value")):
        ax.set_facecolor(GREY)
        mesh = ax.pcolormesh(g["x"], g["t"], field, shading="nearest", cmap=cmap, norm=norm,
                             rasterized=True)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("$x$ (dimensionless)")
        style(ax)
    axes[0].set_ylabel("$t$ (dimensionless)")
    cb = fig.colorbar(mesh, ax=axes, shrink=0.92, pad=0.02, extend="both")
    cb.set_label(r"$(\nu - \nu_{\mathrm{declared}})\,/\,\nu_{\mathrm{declared}}$")
    cb.set_ticks([-100, -10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10, 100])
    cb.set_ticklabels(["−100", "−10", "−1", "−0.1", "−0.01", "0",
                       "0.01", "0.1", "1", "10", "100"])
    axes[0].legend(handles=[Patch(facecolor=GREY, edgecolor="0.6", label="Moju: not identifiable")],
                   loc="upper left", fontsize=8, frameon=True, framealpha=0.9)
    fig.suptitle(
        "Moju vs certified governing viscosity ν (inferred pointwise), laminar 1D Burgers FNO",
        fontsize=11.5,
        fontweight="bold",
    )
    return fig


def fig_accuracy(d):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.2), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.15, 1.0]})
    lim = 300
    for key in ("64x64", "256x128", "1024x256"):
        g = d[key]
        ok = g["ident"] & g["finite"] & np.isfinite(g["nu_m"])
        ax.scatter(rel_dev(g["mid"][ok]), rel_dev(g["nu_m"][ok]), s=4, alpha=0.35, linewidths=0,
                   color=GRID_COLOURS[key], label=f"{key} ({ok.sum():,} points)", rasterized=True)
    ax.plot([-lim, lim], [-lim, lim], color="0.15", lw=0.9, label="Moju = certified")
    ax.axhline(0, color="0.55", lw=0.6, ls=":")
    ax.axvline(0, color="0.55", lw=0.6, ls=":")
    for a in ("x", "y"):
        getattr(ax, f"set_{a}scale")("symlog", linthresh=0.01, linscale=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"certified: $(\nu - \nu_{\mathrm{declared}})/\nu_{\mathrm{declared}}$")
    ax.set_ylabel(r"Moju: $(\tilde\nu - \nu_{\mathrm{declared}})/\nu_{\mathrm{declared}}$")
    ax.set_title(
        "(a) Moju vs certified governing viscosity ν (inferred pointwise)",
        fontsize=11,
        loc="left",
    )
    leg = ax.legend(loc="upper left", fontsize=8, markerscale=3, frameon=True, framealpha=0.9)
    for h in leg.legend_handles:
        if hasattr(h, "set_alpha"):
            h.set_alpha(1)
    style(ax)

    keys = ["16x17", "64x64", "256x128", "1024x256"]
    med, p90, w1, w10 = [], [], [], []
    for key in keys:
        g = d[key]
        ok = g["ident"] & g["finite"] & np.isfinite(g["nu_m"])
        r = np.abs(g["nu_m"][ok] - g["mid"][ok]) / np.abs(g["mid"][ok])
        med.append(np.median(r))
        p90.append(np.quantile(r, 0.9))
        w1.append((r <= 0.01).mean())
        w10.append((r <= 0.1).mean())
    xs = np.arange(len(keys))
    bx.semilogy(xs, med, "o-", color="#0072B2", lw=1.3, ms=6, label="median")
    bx.semilogy(xs, p90, "s--", color="#D55E00", lw=1.1, ms=5, label="90th percentile")
    bx.set_xticks(xs)
    bx.set_xticklabels(keys)
    bx.set_xlabel("grid ($N_x \\times N_t$)")
    bx.set_ylabel(r"$|\tilde\nu - \nu_{\mathrm{cert,mid}}|\,/\,|\nu_{\mathrm{cert,mid}}|$")
    bx.set_title("(b) Moju relative error vs certified midpoint", fontsize=11, loc="left")
    for i in range(len(keys)):
        bx.annotate(f"{100 * w10[i]:.0f}%\nwithin 10%", (xs[i], p90[i]), textcoords="offset points",
                    xytext=(0, 9), ha="center", va="bottom", fontsize=7.5, color="0.25")
    bx.legend(loc="lower left", fontsize=8, frameon=False)
    bx.set_xlim(-0.5, len(keys) - 0.5)
    bx.set_ylim(min(med) / 3, max(p90) * 30)
    style(bx)
    return fig


def fig_identifiability(d):
    g = d["1024x256"]
    width = (g["hi"] - g["lo"]) / NU
    ident = g["ident"] & g["finite"]
    over = (~g["ident"]) & g["finite"]
    fig, ax = plt.subplots(figsize=(6.4, 3.9), constrained_layout=True)
    w_all = width[ident | over]
    w_all = w_all[w_all > 0]
    bins = np.logspace(np.floor(np.log10(w_all.min())), np.ceil(np.log10(w_all.max())), 50)
    ax.hist(width[ident], bins=bins, histtype="stepfilled", alpha=0.45, color="#0072B2",
            label=f"Moju identifiable ({ident.sum():,})")
    ax.hist(width[over], bins=bins, histtype="step", lw=1.4, color="#D55E00",
            label=f"Moju not identifiable, certificate bounded ({over.sum():,})")
    ax.set_xscale("log")
    ax.set_xlabel(r"certified interval width $(\nu_{\mathrm{upper}} - \nu_{\mathrm{lower}})/\nu_{\mathrm{declared}}$")
    ax.set_ylabel("number of points")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    style(ax)
    return fig


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = FIGURES / name
    for ext in ("pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{ext}"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))


def main():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    d = load()
    save(fig_maps(d), "burgers_implied_nu")
    save(fig_accuracy(d), "burgers_implied_nu_accuracy")
    save(fig_identifiability(d), "burgers_implied_nu_identifiability")


if __name__ == "__main__":
    main()
