#!/usr/bin/env python3
"""Publication-quality figures for S1–S4 Phase-2 results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/design/figures_2.8.0"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _savefig(name: str):
    path = FIG / name
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print("wrote", path)


def fig_s1():
    m = json.loads((ROOT / "docs/design/_item_s1_metrics.json").read_text())
    amps = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, setname in zip(axes, ("primary", "confirmation")):
        det = m["sets"][setname]["detection_clean"]
        ax.plot(amps, [det["budget"][str(a)] for a in amps], "o-", color="#1b4f72", label="budget")
        ax.plot(amps, [det["law"][str(a)] for a in amps], "s--", color="#b9770e", label="law")
        ax.axhline(0.95, color="0.3", ls=":", lw=1)
        ax.axvline(3.0, color="0.5", ls="--", lw=0.8)
        ax.set_xlabel(r"amplitude / $E_{\mathrm{floor}}$")
        ax.set_title(setname)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xscale("log")
        ax.set_xticks(amps)
        ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    axes[0].set_ylabel("detection rate")
    axes[0].legend(loc="lower right")
    fig.suptitle("S1 detection vs amplitude (clean twins, frame off)", y=1.02)
    _savefig("s1_detection_vs_amplitude.png")

    # FAR with UCB
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    labels, fars, ucbs = [], [], []
    for setname in ("primary", "confirmation"):
        for kind in ("budget", "law"):
            row = m["sets"][setname]["far"][kind]
            labels.append(f"{setname}\n{kind}")
            fars.append(row["far"])
            ucbs.append(row["ucb95"])
    x = np.arange(len(labels))
    ax.bar(x, fars, color="#1b4f72", width=0.55, label="FAR")
    ax.errorbar(x, fars, yerr=[np.zeros(len(fars)), np.array(ucbs) - np.array(fars)], fmt="none", ecolor="#922b21", capsize=4, label="95% UCB")
    ax.axhline(0.02, color="0.2", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("false-alarm rate")
    ax.set_title("S1 FAR on noisy twins (frame on), n=150/set")
    ax.legend()
    ax.set_ylim(0, max(0.03, max(ucbs) * 1.2))
    _savefig("s1_far_ucb.png")

    # per-σ law detection
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = {"white_0.0001": "#1b4f72", "white_0.001": "#5dade2", "pink_0.0001": "#b9770e", "pink_0.001": "#e67e22"}
    for key, style in colors.items():
        d = m["sets"]["primary"]["detection_by_noise"][key]["law"]
        ax.plot(amps, [d[str(a)] for a in amps], "o-", color=style, label=key.replace("_", " σ="))
    ax.axhline(0.95, color="0.3", ls=":", lw=1)
    ax.axvline(3.0, color="0.5", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(amps)
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel(r"amplitude / $E_{\mathrm{floor}}$")
    ax.set_ylabel("law detection rate")
    ax.set_title("S1 law detection by noise colour/σ (primary)")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    _savefig("s1_detection_by_noise.png")


def fig_s2():
    m = json.loads((ROOT / "docs/design/_item_s2_metrics.json").read_text())
    amps = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, setname in zip(axes, ("primary", "confirmation")):
        det = m["sets"][setname]["detection"]
        ax.plot(amps, [det[str(a)] for a in amps], "o-", color="#1b4f72")
        ax.axhline(0.95, color="0.3", ls=":", lw=1)
        ax.axvline(3.0, color="0.5", ls="--", lw=0.8)
        ax.set_xlabel(r"mismatch / $\varepsilon_F$")
        ax.set_title(setname)
        ax.set_xscale("log")
        ax.set_xticks(amps)
        ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("detection rate")
    fig.suptitle("S2 Stokes force-mismatch detection", y=1.02)
    _savefig("s2_detection_vs_amplitude.png")

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    labels, fars, ucbs = [], [], []
    for setname in ("primary", "confirmation"):
        for kind in ("stokes", "accel"):
            row = m["sets"][setname]["far"][kind]
            labels.append(f"{setname}\n{kind}")
            fars.append(row["far"])
            ucbs.append(row["ucb95"])
    x = np.arange(len(labels))
    ax.bar(x, fars, color="#1b4f72", width=0.55)
    ax.errorbar(x, fars, yerr=[np.zeros(len(fars)), np.array(ucbs) - np.array(fars)], fmt="none", ecolor="#922b21", capsize=4)
    ax.axhline(0.02, color="0.2", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("false-alarm rate")
    ax.set_title("S2 FAR on consistent pairs, n=150/class/set (95% UCB)")
    ax.set_ylim(0, max(0.03, max(ucbs) * 1.2))
    _savefig("s2_far_ucb.png")

    # E_interp vs grid
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for kind, color in (("stokes", "#1b4f72"), ("accel", "#b9770e")):
        rows = m["e_interp_vs_grid"][kind]
        ax.plot([r["N"] for r in rows], [r["E_interp"] for r in rows], "o-", color=color, label=kind)
    ax.set_xlabel("grid points per axis $N$")
    ax.set_ylabel(r"$E_{\mathrm{interp}}$")
    ax.set_title(r"S2 $E_{\mathrm{interp}}$ vs resolution ($C_{\mathrm{interp}}=1$)")
    ax.legend()
    _savefig("s2_e_interp_vs_grid.png")


def fig_s3():
    m = json.loads((ROOT / "docs/design/_item_s3_metrics.json").read_text())
    pts = m["sets"]["primary"]["estimate_samples"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for ax, key, true_key, hkey, title in (
        (axes[0], "Cm", "Cm_true", "hCm", r"$C_m$"),
        (axes[1], "Cv", "Cv_true", "hCv", r"$C_v$"),
    ):
        x = np.arange(len(pts))
        est = [p[key] for p in pts]
        tru = [p[true_key] for p in pts]
        err = [p[hkey] for p in pts]
        ax.errorbar(x, est, yerr=err, fmt="o", color="#1b4f72", capsize=3, label="estimate ± half-width")
        ax.plot(x, tru, "s--", color="#b9770e", label="truth")
        ax.set_xlabel("sample index")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(r"S3 coefficient estimates (primary, white $\sigma=10^{-4}$)", y=1.02)
    _savefig("s3_estimates_with_intervals.png")

    # sharpness bars
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    sharp = m["sets"]["primary"]["sharpness_by_noise"]
    keys = list(sharp.keys())
    xm = np.arange(len(keys))
    ax.bar(xm - 0.15, [sharp[k]["sharpness_Cm_median"] for k in keys], 0.3, color="#1b4f72", label=r"$C_m$")
    ax.bar(xm + 0.15, [sharp[k]["sharpness_Cv_median"] for k in keys], 0.3, color="#b9770e", label=r"$C_v$")
    ax.set_xticks(xm)
    ax.set_xticklabels([k.replace("_", "\nσ=") for k in keys], fontsize=8)
    ax.set_ylabel("median relative half-width")
    ax.set_title("S3 interval sharpness by noise (primary)")
    ax.legend()
    _savefig("s3_sharpness_by_noise.png")


def fig_s4():
    m = json.loads((ROOT / "docs/design/_item_s4_metrics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    cats = ["in_band", "out_of_band", "outside_validity_range"]
    for ax, setname in zip(axes, ("primary", "confirmation")):
        rates = m["sets"][setname]["rates"]
        ax.bar(np.arange(3), [rates[c] for c in cats], color=["#196f3d", "#922b21", "#5d6d7e"])
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(["in-band", "out-of-band", "outside\nvalidity"], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(setname)
        ax.axhline(1.0, color="0.4", ls=":", lw=0.8)
    axes[0].set_ylabel("correct status rate")
    fig.suptitle("S4 reference-relation classification", y=1.02)
    _savefig("s4_status_rates.png")


def main():
    fig_s1()
    fig_s2()
    fig_s3()
    fig_s4()


if __name__ == "__main__":
    main()
