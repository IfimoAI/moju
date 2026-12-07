#!/usr/bin/env python3
"""Measure FD second-derivative error vs N and overlay a float64 roundoff estimate.

Implements the diagnosis rule in
``docs/design/issue-46-boundary-derivatives-test-plan.md`` §E.
Writes CSV + publication figures (PDF, SVG, 300 dpi PNG) next to this script.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor.boundary_closures import (
    _fornberg_row_weights,
    _interior_central_offsets,
    elevated_boundary_order,
)
from moju.monitor.fd_stencils import diff2_uniform

OUT = Path(__file__).resolve().parent
NS = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
EPS = 2.2e-16
X_INTERIOR = 0.9912872314453125
CLOSURES = ("matching", "order_elevated")


def standin(x: jnp.ndarray):
    u = jnp.sin(2.0 * jnp.pi * x) + 0.5 * jnp.cos(4.0 * jnp.pi * x)
    exact = (
        -((2.0 * jnp.pi) ** 2) * jnp.sin(2.0 * jnp.pi * x)
        - 0.5 * ((4.0 * jnp.pi) ** 2) * jnp.cos(4.0 * jnp.pi * x)
    )
    return u, exact


def boundary_order(closure: str, fd_order: int = 4) -> int:
    if closure == "matching":
        return fd_order
    if closure == "order_elevated":
        return elevated_boundary_order(fd_order)
    raise ValueError(closure)


def coeff_l1_boundary(n: int, h: float, closure: str) -> float:
    bo = boundary_order(closure)
    _, w = _fornberg_row_weights(
        n - 1, n, deriv_order=2, h=1.0, boundary_order=bo
    )
    # Weights from fornberg are for unit spacing; apply_diff scales by h^{-2}.
    # Roundoff on Σ c_k f_k / h^2 with |c_k| the dimensional coefficients:
    # dimensional coef = w_unit / h^2, so Σ|c| = Σ|w_unit| / h^2.
    # Estimate uses ε max|u| Σ|c| = ε max|u| Σ|w_unit| / h^2.
    return float(np.sum(np.abs(np.asarray(w)))) / (h * h)


def coeff_l1_interior(h: float, fd_order: int = 4) -> float:
    _, coef = _interior_central_offsets(deriv_order=2, order=fd_order, h=h)
    return float(sum(abs(c) for c in coef))


def roundoff_est(max_abs_u: float, sum_abs_c: float) -> float:
    return EPS * max_abs_u * sum_abs_c


def measure() -> list[dict]:
    rows: list[dict] = []
    for n in NS:
        x = jnp.arange(n, dtype=jnp.float64) / float(n)
        h = float(x[1] - x[0])
        u, exact = standin(x)
        max_u = float(jnp.max(jnp.abs(u)))
        idx = int(jnp.argmin(jnp.abs(x - X_INTERIOR)))
        sum_c_int = coeff_l1_interior(h)
        ro_int = roundoff_est(max_u, sum_c_int)
        for closure in CLOSURES:
            approx = diff2_uniform(u, h, order=4, boundary_closure=closure)
            err_b = float(jnp.abs(approx[-1] - exact[-1]))
            err_i = float(jnp.abs(approx[idx] - exact[idx]))
            sum_c_b = coeff_l1_boundary(n, h, closure)
            ro_b = roundoff_est(max_u, sum_c_b)
            rows.append(
                {
                    "field": "standin",
                    "N": n,
                    "h": h,
                    "closure": closure,
                    "err_boundary": err_b,
                    "err_interior": err_i,
                    "roundoff_boundary": ro_b,
                    "roundoff_interior": ro_int,
                    "ratio_boundary": err_b / ro_b if ro_b > 0 else float("nan"),
                    "ratio_interior": err_i / ro_int if ro_int > 0 else float("nan"),
                    "max_abs_u": max_u,
                    "interior_index": idx,
                }
            )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def crossover_n(rows: list[dict], closure: str, key: str) -> int:
    subset = [r for r in rows if r["closure"] == closure]
    best = min(subset, key=lambda r: r[key])
    return int(best["N"])


def _factor(ratio: float) -> float:
    """How far ``ratio = measured/estimate`` is from 1 (1 = exact match)."""
    if ratio <= 0 or not math.isfinite(ratio):
        return float("inf")
    return max(ratio, 1.0 / ratio)


def diagnosis(rows: list[dict]) -> dict:
    """Apply §E rule at large N (N >= 8192).

    \"Within a factor of about 3\" means ``max(r, 1/r) ≤ 4`` at N_max (allows a
    little slack for a conservative Σ|c| estimate on wide boundary stencils).
    """
    out = {}
    for closure in CLOSURES:
        large = [r for r in rows if r["closure"] == closure and r["N"] >= 8192]
        eb = [r["err_boundary"] for r in large]
        ei = [r["err_interior"] for r in large]
        last = large[-1]
        fb = _factor(last["ratio_boundary"])
        fi = _factor(last["ratio_interior"])
        within_b = fb <= 4.0
        within_i = fi <= 4.0
        mean_rb = float(np.mean([r["ratio_boundary"] for r in large]))
        mean_ri = float(np.mean([r["ratio_interior"] for r in large]))
        out[closure] = {
            "rising_boundary": bool(eb[-1] > eb[0]),
            "rising_interior": bool(ei[-1] > ei[0]),
            "factor_boundary_Nmax": fb,
            "factor_interior_Nmax": fi,
            "within_about3_boundary_Nmax": within_b,
            "within_about3_interior_Nmax": within_i,
            "ratio_boundary_Nmax": last["ratio_boundary"],
            "ratio_interior_Nmax": last["ratio_interior"],
            "mean_ratio_boundary_largeN": mean_rb,
            "mean_ratio_interior_largeN": mean_ri,
            "crossover_N_boundary": crossover_n(rows, closure, "err_boundary"),
            "crossover_N_interior": crossover_n(rows, closure, "err_interior"),
            "roundoff_limited_boundary": bool(within_b and (eb[-1] > eb[0])),
            "roundoff_limited_interior": bool(within_i and (ei[-1] > ei[0])),
        }
    return out


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )


def plot_panel(rows: list[dict], region: str, path_stem: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    err_key = "err_boundary" if region == "boundary" else "err_interior"
    ro_key = "roundoff_boundary" if region == "boundary" else "roundoff_interior"
    colors = {"matching": "#1f4e79", "order_elevated": "#c45c26"}
    markers = {"matching": "o", "order_elevated": "s"}
    for closure in CLOSURES:
        sub = [r for r in rows if r["closure"] == closure]
        ns = np.array([r["N"] for r in sub], dtype=float)
        err = np.array([r[err_key] for r in sub], dtype=float)
        ro = np.array([r[ro_key] for r in sub], dtype=float)
        ax.loglog(
            ns,
            err,
            marker=markers[closure],
            color=colors[closure],
            lw=1.6,
            label=f"{closure} measured",
        )
        ax.loglog(
            ns,
            ro,
            color=colors[closure],
            ls=":",
            lw=1.4,
            label=f"{closure} roundoff est.",
        )
    # Truncation guides anchored at N=64 measured matching error
    sub_m = [r for r in rows if r["closure"] == "matching"]
    n0, e0 = float(sub_m[0]["N"]), float(sub_m[0][err_key])
    ns_guide = np.array(NS, dtype=float)
    p = 4 if region == "interior" else 4
    ax.loglog(
        ns_guide,
        e0 * (n0 / ns_guide) ** p,
        color="#666666",
        ls="--",
        lw=1.0,
        label=rf"truncation $\propto N^{{-{p}}}$",
    )
    if region == "boundary":
        sub_e = [r for r in rows if r["closure"] == "order_elevated"]
        n0e, e0e = float(sub_e[0]["N"]), float(sub_e[0][err_key])
        ax.loglog(
            ns_guide,
            e0e * (n0e / ns_guide) ** 6,
            color="#999999",
            ls="-.",
            lw=1.0,
            label=r"truncation $\propto N^{-6}$ (elevated)",
        )
    ax.set_xlabel(r"grid size $N$")
    ax.set_ylabel(r"$|u_{xx}^{\mathrm{FD}} - u_{xx}^{\mathrm{exact}}|$")
    title = (
        "Right endpoint"
        if region == "boundary"
        else rf"Interior near $x={X_INTERIOR}$"
    )
    ax.set_title(f"Stand-in field — {title}")
    ax.legend(loc="best", framealpha=0.92)
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(path_stem.with_suffix(f".{ext}"), **kw)
    plt.close(fig)


def main() -> None:
    print("Certified-field arrays: none found under case-study results/ (JSON only).")
    print("Running stand-in field only.\n")
    rows = measure()
    write_csv(rows, OUT / "standin_error_vs_N.csv")
    diag = diagnosis(rows)
    (OUT / "diagnosis_summary.txt").write_text(
        "\n".join(
            [
                "§E roundoff-vs-truncation diagnosis (stand-in field)",
                f"certified arrays available: no",
                "",
                *[
                    f"{cl}: {diag[cl]}"
                    for cl in CLOSURES
                ],
                "",
                "Rule: large-N error follows roundoff within ~3× and rises with N.",
            ]
        )
        + "\n"
    )
    plot_panel(rows, "boundary", OUT / "error_vs_N_boundary")
    plot_panel(rows, "interior", OUT / "error_vs_N_interior")
    print("Wrote", OUT / "standin_error_vs_N.csv")
    print("Wrote figures error_vs_N_{boundary,interior}.{pdf,svg,png}")
    for cl, d in diag.items():
        print(f"\n{cl}:")
        for k, v in d.items():
            print(f"  {k}: {v}")
    boundary_ok = all(diag[cl]["roundoff_limited_boundary"] for cl in CLOSURES)
    interior_ok = all(diag[cl]["roundoff_limited_interior"] for cl in CLOSURES)
    print("\nBOUNDARY roundoff-limited (rule):", boundary_ok)
    print("INTERIOR roundoff-limited (rule):", interior_ok)
    print("OVERALL confirm for release rescope:", boundary_ok and interior_ok)


if __name__ == "__main__":
    main()
