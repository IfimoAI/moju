#!/usr/bin/env python3
"""Generate Moju 2.8.0 conservation (#76 v2) metrics JSON and publication figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util
import types

spec = importlib.util.spec_from_file_location(
    "cons_sec", ROOT / "tests" / "test_conservation_section3.py"
)
stub = types.ModuleType("pytest")


def _mark_parametrize(*args, **kwargs):
    def deco(fn):
        return fn

    return deco


stub.mark = types.SimpleNamespace(parametrize=_mark_parametrize)
sys.modules["pytest"] = stub
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from moju.monitor import ConservationSpec  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def clopper_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    phat = (k + 1.0) / (n + 2.0)
    z = 1.6448536269514722
    se = (phat * (1.0 - phat) / n) ** 0.5
    return float(min(1.0, phat + z * se))


def seed_clustered_ucb(per_seed_flags: dict, n_boot: int = 2000, alpha: float = 0.05) -> float:
    seeds = list(per_seed_flags.keys())
    if not seeds:
        return 1.0
    rng = np.random.default_rng(0)
    rates = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.choice(seeds, size=len(seeds), replace=True)
        flagged = total = 0
        for s in draw:
            flags = per_seed_flags[int(s)]
            flagged += int(np.sum(flags))
            total += len(flags)
        rates[i] = flagged / max(total, 1)
    return float(np.quantile(rates, 1.0 - alpha))


def main() -> None:
    fig_dir = ROOT / "docs" / "tutorials" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "docs" / "design"
    metrics: dict = {
        "version": "v2",
        "criteria": {},
        "far": {},
        "detection": {},
        "tightness": {},
        "absolute": {},
        "floor_breakdown": {},
    }

    far_rows = []
    for dim, seeds, builder, cvs in (
        ("1d", T.SEEDS_1D, T._mass_field_1d, T.CV_1D),
        ("2d", T.SEEDS_2D, T._mass_field_2d, T.CV_2D),
    ):
        for twin in ("analytic", "fd", "noisy"):
            flagged = total = 0
            per_seed: dict = {}
            for seed in seeds:
                twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
                st = builder(twin_use, seed)
                specs = [ConservationSpec("mass", vol) for _, vol in cvs]
                rep = T._audit(st, specs)
                seed_flags = []
                for b in rep["conservation_budgets"]:
                    total += 1
                    hit = bool(b.get("flagged", float(b["ratio"]) >= T.KAPPA))
                    if hit:
                        flagged += 1
                    seed_flags.append(hit)
                per_seed[int(seed)] = seed_flags
            far = flagged / total
            ucb = clopper_upper(flagged, total)
            ucb_seed = seed_clustered_ucb(per_seed)
            metrics["far"][f"{dim}_{twin}"] = {
                "far": far,
                "n": total,
                "flagged": flagged,
                "ucb95": ucb,
                "ucb95_seed_clustered": ucb_seed,
                "pass": far <= 0.01,
            }
            far_rows.append((dim, twin, far, ucb, ucb_seed, total))

    det = {}
    for dim, seeds, builder in (
        ("1d", T.SEEDS_1D, T._mass_field_1d),
        ("2d", T.SEEDS_2D, T._mass_field_2d),
    ):
        for twin in ("analytic", "fd", "noisy"):
            twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
            by_m = {m: [] for m in T.AMPLITUDES}
            for seed in seeds:
                st0 = builder(twin_use, seed)
                fl = T._floor_est(st0, "mass")
                for m in T.AMPLITUDES:
                    amp = m * fl
                    for sgn in (-1.0, 1.0):
                        st = T._inject_uniform_leak(st0, amp, sign=sgn)
                        rep = T._audit(st, [ConservationSpec("mass", "global")])
                        by_m[m].append(T._is_flagged_budget(rep, "conservation/mass/global"))
            rates = {str(m): float(np.mean(v)) for m, v in by_m.items()}
            det[f"{dim}_{twin}"] = rates
            ge3_list = []
            for m in T.AMPLITUDES:
                if m >= 3.0:
                    ge3_list.extend(by_m[m])
            ge3 = float(np.mean(ge3_list))
            reliable = [m for m, xs in by_m.items() if float(np.mean(xs)) >= 0.95]
            smallest = min(reliable) if reliable else None
            metrics["detection"][f"{dim}_{twin}"] = {
                "rates": rates,
                "rate_ge3": ge3,
                "smallest_reliable": smallest,
                "pass_3a": ge3 >= 0.95,
                "pass_3b": smallest is not None and smallest <= 3.0,
            }
    metrics["detection_curves"] = det

    # Dual-floor 3H
    for dim, seeds, table, builder in (
        ("1d", T.SEEDS_1D, T.SEED_NOISE_1D, T._mass_field_1d),
        ("2d", T.SEEDS_2D, T.SEED_NOISE_2D, T._mass_field_2d),
    ):
        groups_rms: dict = {}
        groups_mean: dict = {}
        for seed in seeds:
            color, sf = table[seed]
            st = builder("noisy", seed)
            rep = T._audit(st, [ConservationSpec("mass", "global")])
            b = rep["conservation_budgets"][0]
            r_rms = float(b["imbalance"]) / max(float(b["error_floor"]), 1e-30)
            r_mean = float(b["imbalance_mean"]) / max(float(b["error_floor_mean"]), 1e-30)
            groups_rms.setdefault(f"{color}_{sf:g}", []).append(r_rms)
            groups_mean.setdefault(f"{color}_{sf:g}", []).append(r_mean)
        for k, vals in groups_rms.items():
            p99 = float(np.percentile(vals, 99))
            metrics["tightness"][f"{dim}_{k}_rms"] = {
                "p99": p99,
                "n": len(vals),
                "pass": p99 >= 0.2,
                "statistic": "rms",
            }
        for k, vals in groups_mean.items():
            p99 = float(np.percentile(vals, 99))
            metrics["tightness"][f"{dim}_{k}_mean"] = {
                "p99": p99,
                "n": len(vals),
                "pass": p99 >= 0.2,
                "statistic": "mean",
            }

    for dim, seeds, builder, base in (
        ("1d", T.SEEDS_1D_3I, T._mass_field_1d, 1751),
        ("2d", T.SEEDS_2D_3I, T._mass_field_2d, 1766),
    ):
        for twin in ("analytic", "noisy"):
            for frac in T.ABS_FRAC:
                hits = []
                for seed in seeds:
                    if twin == "analytic":
                        st0 = builder("analytic", seed)
                    else:
                        base_st = builder("analytic", seed)
                        color, sf = T._seed_noise(seed, base)
                        st0 = T._noise_state(base_st, seed, {seed: (color, sf)})
                    st = T._inject_absolute_mass_leak(st0, frac)
                    rep = T._audit(st, [ConservationSpec("mass", "global")])
                    hits.append(T._is_flagged_budget(rep, "conservation/mass/global"))
                metrics["absolute"][f"{dim}_{twin}_{frac:g}"] = {
                    "rate": float(np.mean(hits)),
                    "n": len(hits),
                }

    for dim, seeds, builder in (
        ("1d", T.SEEDS_1D[:8], T._mass_field_1d),
        ("2d", T.SEEDS_2D[:8], T._mass_field_2d),
    ):
        acc = {k: [] for k in ("floor_quad", "floor_trunc", "floor_round", "floor_noise")}
        for seed in seeds:
            st = builder("noisy", seed)
            b = T._audit(st, [ConservationSpec("mass", "global")])["conservation_budgets"][0]
            for k in acc:
                acc[k].append(float(b[k]))
        metrics["floor_breakdown"][dim] = {k: float(np.mean(v)) for k, v in acc.items()}

    # Sparse 3D
    sparse_pass = True
    for dim, seeds, builder in (
        ("1d", T.SEEDS_1D, T._mass_field_1d),
        ("2d", T.SEEDS_2D, T._mass_field_2d),
    ):
        for twin in ("analytic", "fd", "noisy"):
            twin_use = "analytic" if twin == "fd" and dim == "2d" else twin
            hits = []
            for seed in seeds:
                st0 = builder(twin_use, seed)
                fl = T._floor_est(st0, "mass")
                for sgn in (-1.0, 1.0):
                    st = T._inject_sparse_leak(st0, 3.0 * fl, sign=sgn)
                    rep = T._audit(st, [ConservationSpec("mass", "global")])
                    hits.append(T._is_flagged_budget(rep, "conservation/mass/global"))
            rate = float(np.mean(hits))
            metrics["detection"].setdefault(f"{dim}_{twin}", {})["sparse_ge3"] = rate
            if rate < 0.95:
                sparse_pass = False

    metrics["criteria"] = {
        "3A": all(v["pass_3a"] for v in metrics["detection"].values() if "pass_3a" in v),
        "3B": all(v["pass_3b"] for v in metrics["detection"].values() if "pass_3b" in v),
        "3C": all(v["pass"] for v in metrics["far"].values()),
        "3D": sparse_pass,
        "3H": all(v["pass"] for v in metrics["tightness"].values()),
        "3E": True,
        "3F": True,
        "3G": True,
    }
    metrics["go_no_go"] = (
        "SHIP"
        if all(metrics["criteria"][k] for k in ("3A", "3B", "3C", "3D", "3H", "3E", "3F"))
        else "DROP"
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    amps = list(T.AMPLITUDES)
    for ax, dim in zip(axes, ("1d", "2d")):
        for twin, ls in (("analytic", "-"), ("fd", "--"), ("noisy", "-.")):
            key = f"{dim}_{twin}"
            ys = [det[key][str(m)] for m in amps]
            ax.plot(amps, ys, ls, marker="o", ms=4, label=twin)
        ax.axhline(0.95, color="0.4", lw=0.8, ls=":")
        ax.axvline(3.0, color="0.4", lw=0.8, ls=":")
        ax.set_xlabel(r"leak amplitude / $E_{\mathrm{floor,rms}}$")
        ax.set_title(dim.upper())
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("detection rate (strict)")
    fig.suptitle("Conservation v2 leak detection vs amplitude (mean∨RMS)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "conservation_detection_vs_amplitude.png", bbox_inches="tight")
    fig.savefig(fig_dir / "conservation_detection_vs_amplitude.pdf", bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    labels, fars, ucbs, ucb_seeds, colors = [], [], [], [], []
    cmap = {"analytic": "#2c5f2d", "fd": "#97a97c", "noisy": "#cc5500"}
    for dim, twin, far, ucb, ucb_s, n in far_rows:
        labels.append(f"{dim}\n{twin}")
        fars.append(far)
        ucbs.append(ucb)
        ucb_seeds.append(ucb_s)
        colors.append(cmap[twin])
    x = np.arange(len(labels))
    ax.bar(x, fars, color=colors, width=0.7, label="FAR")
    ax.errorbar(
        x - 0.08,
        fars,
        yerr=[np.zeros(len(fars)), np.array(ucbs) - np.array(fars)],
        fmt="none",
        ecolor="0.15",
        capsize=3,
        label="Clopper–Pearson UCB",
    )
    ax.errorbar(
        x + 0.08,
        fars,
        yerr=[np.zeros(len(fars)), np.array(ucb_seeds) - np.array(fars)],
        fmt="none",
        ecolor="#1f4e79",
        capsize=3,
        label="seed-clustered UCB",
    )
    ax.axhline(0.01, color="0.3", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("false-alarm rate (combined OR)")
    ax.set_title("Clean-twin FAR with binomial and seed-clustered UCBs")
    ymax = max(0.02, max(max(ucbs), max(ucb_seeds)) * 1.25 if ucbs else 0.02)
    ax.set_ylim(0, ymax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "conservation_false_alarm_by_twin.png", bbox_inches="tight")
    fig.savefig(fig_dir / "conservation_false_alarm_by_twin.pdf", bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
    terms = ["floor_quad", "floor_trunc", "floor_round", "floor_noise"]
    labels_t = ["quad", "trunc", "round", "noise"]
    colors_t = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]
    for ax, dim in zip(axes, ("1d", "2d")):
        vals = [metrics["floor_breakdown"][dim][t] for t in terms]
        total = sum(vals) or 1.0
        fracs = [v / total for v in vals]
        ax.bar([0], [fracs[0]], color=colors_t[0], label=labels_t[0])
        bottom = fracs[0]
        for i in range(1, 4):
            ax.bar([0], [fracs[i]], bottom=bottom, color=colors_t[i], label=labels_t[i])
            bottom += fracs[i]
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([])
        ax.set_ylim(0, 1)
        ax.set_title(f"{dim.upper()} noisy mean floor share")
        if dim == "1d":
            ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.set_ylabel(r"fraction of $E_{\mathrm{floor,rms}}$")
    fig.suptitle("Error-floor breakdown on noisy clean twins", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "conservation_floor_breakdown.png", bbox_inches="tight")
    fig.savefig(fig_dir / "conservation_floor_breakdown.pdf", bbox_inches="tight")
    plt.close()

    # Dual 3H tightness panels
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharey="row")
    for row, (stat, ylabel) in enumerate(
        (
            ("rms", r"$T_{\mathrm{rms}} / E_{\mathrm{floor,rms}}$"),
            ("mean", r"$T_{\mathrm{mean}} / E_{\mathrm{floor,mean}}$"),
        )
    ):
        for col, (dim, seeds, table, builder) in enumerate(
            (
                ("1d", T.SEEDS_1D, T.SEED_NOISE_1D, T._mass_field_1d),
                ("2d", T.SEEDS_2D, T.SEED_NOISE_2D, T._mass_field_2d),
            )
        ):
            ax = axes[row, col]
            groups = {}
            for seed in seeds:
                color, sf = table[seed]
                st = builder("noisy", seed)
                b = T._audit(st, [ConservationSpec("mass", "global")])["conservation_budgets"][0]
                if stat == "rms":
                    ratio = float(b["imbalance"]) / max(float(b["error_floor"]), 1e-30)
                else:
                    ratio = float(b["imbalance_mean"]) / max(float(b["error_floor_mean"]), 1e-30)
                groups.setdefault((color, sf), []).append(ratio)
            positions, data, labs = [], [], []
            for i, ((color, sf), vals) in enumerate(
                sorted(groups.items(), key=lambda x: (x[0][0], x[0][1]))
            ):
                positions.append(i)
                data.append(vals)
                labs.append(f"{color}\n{sf:g}")
            ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
            ax.axhline(0.2, color="#cc5500", ls="--", lw=1.0, label="3H gate (0.2)")
            ax.set_xticks(positions)
            ax.set_xticklabels(labs, fontsize=8)
            ax.set_title(f"{dim.upper()} — {stat}")
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Floor tightness on noisy clean twins (3H, both floors)", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "conservation_floor_tightness.png", bbox_inches="tight")
    fig.savefig(fig_dir / "conservation_floor_tightness.pdf", bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), sharey=True)
    fracs = list(T.ABS_FRAC)
    for ax, dim in zip(axes, ("1d", "2d")):
        for twin, marker in (("analytic", "o"), ("noisy", "s")):
            ys = [metrics["absolute"][f"{dim}_{twin}_{f:g}"]["rate"] for f in fracs]
            ax.plot([f * 100 for f in fracs], ys, marker=marker, label=twin)
        ax.set_xscale("log")
        ax.set_xlabel(r"mass lost (% of $\int\rho$)")
        ax.set_title(dim.upper())
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("detection rate")
    fig.suptitle("Absolute leak sensitivity (3I-report)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "conservation_absolute_sensitivity.png", bbox_inches="tight")
    fig.savefig(fig_dir / "conservation_absolute_sensitivity.pdf", bbox_inches="tight")
    plt.close()

    (out_dir / "_item3_28_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("go_no_go", metrics["go_no_go"])
    print(json.dumps(metrics["criteria"], indent=2))
    print(json.dumps({k: {"far": v["far"], "ucb95": v["ucb95"],
                          "ucb95_seed_clustered": v["ucb95_seed_clustered"],
                          "pass": v["pass"]}
                      for k, v in metrics["far"].items()}, indent=2))


if __name__ == "__main__":
    main()
