#!/usr/bin/env python3
"""Generate publication figures for docs/tutorials/strakeline-cylinder-pack.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor import (
    BoundarySpec,
    ConservationSpec,
    FrameAccelerationSpec,
    OscillatorSpec,
    ResidualEngine,
    audit,
)
from moju.monitor.reference_registry import ReferenceRelationRegistry, check_reference

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "tutorials" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
    }
)


def _cylinder_field(n: int = 96, nt: int = 24, r: float = 0.12):
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    t = np.linspace(0.0, 1.0, nt)
    hx = float(x[1] - x[0])
    hy = float(y[1] - y[0])
    ht = float(t[1] - t[0]) if nt > 1 else 1.0
    X, Y = np.meshgrid(x, y, indexing="xy")
    xc = yc = 0.5
    dx, dy = X - xc, Y - yc
    rr = np.sqrt(dx * dx + dy * dy) + 1e-30
    cos_th = dx / rr
    sin_th = dy / rr
    ux = 1.0 * (1.0 - (r * r) / (rr * rr) * (2.0 * cos_th * cos_th - 1.0))
    uy = 1.0 * (-(r * r) / (rr * rr) * (2.0 * cos_th * sin_th))
    inside = rr <= r
    ux = np.where(inside, 0.0, ux)
    uy = np.where(inside, 0.0, uy)
    a_peak = 0.02
    a_t = a_peak * np.sin(2.0 * np.pi * t)
    u_mag = np.zeros((nt, n, n), dtype=float)
    for it in range(nt):
        shift = float(np.sum(a_t[: it + 1]) * ht)
        u_mag[it] = np.hypot(ux - shift * 0.0, uy)  # speed field for BC
        # keep potential field stationary for BC demo; frame uses 1D strip
        u_mag[it] = np.hypot(ux, uy)
    rho = np.ones((nt, n, n), dtype=float)
    momentum = rho * u_mag
    momentum_flux_x = np.zeros((nt, n, n), dtype=float)
    momentum_flux_y = np.zeros((nt, n, n), dtype=float)
    delta = 1.5 * hx
    wall = np.abs(rr - r) <= delta
    wall3 = np.broadcast_to(wall[None, ...], (nt, n, n)).copy()
    state = {
        "x": x,
        "y": y,
        "t": t,
        "hx": hx,
        "hy": hy,
        "ht": ht,
        "u": u_mag,
        "ux_snap": ux,
        "uy_snap": uy,
        "rho": rho,
        "momentum": momentum,
        "momentum_flux": momentum_flux_x,
        "momentum_flux_x": momentum_flux_x,
        "momentum_flux_y": momentum_flux_y,
    }
    return state, wall3, rr, r, a_t


def fig_flow_and_mask():
    state, wall3, rr, r, _ = _cylinder_field()
    ux = state["ux_snap"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    im0 = axes[0].imshow(
        ux.T, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r", vmin=-0.5, vmax=1.5
    )
    axes[0].add_patch(plt.Circle((0.5, 0.5), r, fill=False, color="k", lw=1.2))
    axes[0].set_title(r"Synthetic $u_x$ (potential cylinder)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[1].imshow(wall3[0].T, origin="lower", extent=[0, 1, 0, 1], cmap="Greys")
    axes[1].add_patch(plt.Circle((0.5, 0.5), r, fill=False, color="C0", lw=1.2))
    axes[1].set_title(r"No-slip mask ($\delta=1.5h$)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(FIG / "strakeline_cylinder_flow_mask.png", bbox_inches="tight")
    fig.savefig(FIG / "strakeline_cylinder_flow_mask.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_bc_conservation_frame():
    state, wall3, _, r, a_t = _cylinder_field()
    n = state["u"].shape[1]
    bc = [
        BoundarySpec(
            kind="noslip",
            segment={"name": "cylinder", "mask": wall3},
            value=0.0,
            state_key="u",
        )
    ]
    eng_bc = ResidualEngine(
        laws=[],
        boundary_specs=bc,
        constants={"hx": state["hx"], "hy": state["hy"]},
    )
    res_bc = eng_bc.compute_residuals(state, run_mode="eval", weighted_norms=False)
    rep_bc = audit(eng_bc.log, last_residual_dict=res_bc)
    bc_rows = [
        (k, v)
        for k, v in (rep_bc.get("per_key") or {}).items()
        if "boundary" in str(k) or "noslip" in str(k)
    ]
    bc_flagged = any(bool((v or {}).get("flagged")) for _, v in bc_rows)

    cons = [
        ConservationSpec(
            quantity="momentum",
            volume={
                "name": "wake",
                "bounds_x": (int(0.55 * n), int(0.95 * n)),
                "bounds_y": (int(0.35 * n), int(0.65 * n)),
            },
        )
    ]
    eng_c = ResidualEngine(
        laws=[],
        conservation_specs=cons,
        constants={"hx": state["hx"], "hy": state["hy"], "ht": state["ht"]},
    )
    res_c = eng_c.compute_residuals(state, run_mode="eval", weighted_norms=False)
    rep_c = audit(eng_c.log, last_residual_dict=res_c)
    budgets = rep_c.get("conservation_budgets") or []

    nt = len(a_t)
    t = state["t"]
    ht = state["ht"]
    u1 = np.cumsum(-a_t) * ht
    u1 = u1 - np.mean(u1)
    st1 = {
        "x": np.linspace(0, 1, 64),
        "t": t,
        "hx": 1 / 63,
        "ht": ht,
        "rho": np.ones((nt, 64)),
        "u": np.broadcast_to(u1[:, None], (nt, 64)).copy(),
        "u_t": np.broadcast_to((-a_t)[:, None], (nt, 64)).copy(),
        "momentum": np.broadcast_to(u1[:, None], (nt, 64)).copy(),
        "momentum_flux": np.zeros((nt, 64)),
        "a_frame": np.broadcast_to(a_t[:, None], (nt, 64)).copy(),
    }
    fa = FrameAccelerationSpec(
        a_frame=st1["a_frame"],
        apply_to_conservation=True,
        apply_to_laws=True,
    )
    eng_f = ResidualEngine(
        laws=[],
        conservation_specs=[ConservationSpec(quantity="momentum", volume="global")],
        frame_acceleration=fa,
        constants={"hx": st1["hx"], "ht": ht},
    )
    res_f = eng_f.compute_residuals(st1, run_mode="eval", weighted_norms=False)
    rep_f = audit(eng_f.log, last_residual_dict=res_f)
    frame_budgets = rep_f.get("conservation_budgets") or []

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    axes[0].imshow(wall3[0].T, origin="lower", extent=[0, 1, 0, 1], cmap="Greys", alpha=0.4)
    im = axes[0].imshow(
        state["u"][0].T, origin="lower", extent=[0, 1, 0, 1], cmap="magma", alpha=0.9
    )
    axes[0].add_patch(plt.Circle((0.5, 0.5), r, fill=False, color="w", lw=1.0))
    axes[0].set_title(f"Masked no-slip\nflagged={bc_flagged}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    if budgets:
        b = budgets[0]
        axes[1].bar(
            ["ratio_mean", "ratio_rms"],
            [float(b.get("ratio_mean", 0)), float(b.get("ratio_rms", b.get("ratio", 0)))],
            color="#1b4f72",
        )
        axes[1].axhline(1.0, color="0.3", ls="--", lw=1)
        axes[1].set_title(f"Wake CV conservation\nflagged={bool(b.get('flagged'))}")
        axes[1].set_ylabel(r"$T / E_{\mathrm{floor}}$")
    else:
        axes[1].text(0.5, 0.5, "no budget rows", ha="center", transform=axes[1].transAxes)
        axes[1].set_axis_off()

    axes[2].plot(t, a_t, color="#1b4f72", label=r"$a_{\mathrm{frame}}(t)$")
    flagged_f = bool(frame_budgets and frame_budgets[0].get("flagged"))
    axes[2].set_title(f"Body-frame term on\nbudget flagged={flagged_f}")
    axes[2].set_xlabel("t")
    axes[2].legend(fontsize=8)
    fig.suptitle("Strakeline cylinder pack — BC / conservation / frame", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "strakeline_bc_cons_frame.png", bbox_inches="tight")
    fig.savefig(FIG / "strakeline_bc_cons_frame.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"bc_flagged": bc_flagged, "n_budgets": len(budgets), "n_frame": len(frame_budgets)}


def fig_oscillator_s3():
    nt = 512
    dt = 1.0 / nt
    t = np.arange(nt) * dt
    y = 0.05 * np.sin(2 * np.pi * 3 * t) + 0.03 * np.sin(2 * np.pi * 7 * t)
    ydot = np.gradient(y, dt)
    yddot = np.gradient(ydot, dt)
    rho, D = 1.0, 1.0
    Cm, Cv = 1.2, 0.8
    md = rho * np.pi * D**2 / 4.0
    U = float(np.sqrt(np.mean(ydot**2)) or 1.0)
    F = -Cm * md * yddot - Cv * (rho * D * U) * ydot
    spec = OscillatorSpec(y=y, F_fluid=F, rho=rho, D=D, U=U, dt=dt, name="cyl")
    eng = ResidualEngine(laws=[], oscillator_specs=[spec])
    st = {"y": y, "F": F, "ht": dt, "U": U}
    res = eng.compute_residuals(st, run_mode="eval", weighted_norms=False)
    rep = audit(eng.log, last_residual_dict=res)
    rows = rep.get("oscillator_reports") or []
    row = rows[0] if rows else {}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    axes[0].plot(t, y, color="#1b4f72", label="y")
    fscale = np.max(np.abs(F)) + 1e-30
    axes[0].plot(t, F / fscale * np.max(np.abs(y)), color="#b9770e", alpha=0.85, label="F (scaled)")
    axes[0].set_xlabel("t")
    axes[0].set_title("Synthetic multi-frequency oscillator")
    axes[0].legend(fontsize=8)
    labels = [r"$C_m$", r"$C_v$"]
    true = [Cm, Cv]
    est = [float(row.get("C_m", np.nan)), float(row.get("C_v", np.nan))]
    hw = [
        float(row.get("error_half_width_Cm", 0.0)),
        float(row.get("error_half_width_Cv", 0.0)),
    ]
    x = np.arange(2)
    axes[1].bar(x - 0.15, true, width=0.3, color="0.6", label="true")
    axes[1].bar(x + 0.15, est, width=0.3, color="#1b4f72", label="implied")
    axes[1].errorbar(x + 0.15, est, yerr=hw, fmt="none", ecolor="#922b21", capsize=4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title(r"Governing $C_m$, $C_v$ (inferred) with intervals")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "strakeline_oscillator_cm_cv.png", bbox_inches="tight")
    fig.savefig(FIG / "strakeline_oscillator_cm_cv.pdf", bbox_inches="tight")
    plt.close(fig)
    return row


def fig_reference_s4():
    entry_st = ReferenceRelationRegistry.load("cylinder_st_re_v1").get("cylinder_st_re_v1")
    a, b = float(entry_st["predictor"]["a"]), float(entry_st["predictor"]["b"])
    res = []
    for Re in np.linspace(50, 200, 16):
        st_pred = a * (1.0 - b / Re)
        cd = check_reference("cylinder_cd_re_v1", {"Re": float(Re), "Cd": 1.2})
        band = cd.get("band") or [np.nan, np.nan]
        res.append((Re, st_pred, band[0], band[1], cd["status"]))
    Re = np.array([r[0] for r in res])
    st = np.array([r[1] for r in res])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    axes[0].plot(Re, st, "o-", color="#1b4f72", label="St predictor")
    axes[0].axhline(0.16, color="#b9770e", ls="--", label="example St=0.16")
    axes[0].set_xlabel("Re")
    axes[0].set_ylabel("St")
    axes[0].set_title("Cylinder St–Re relation")
    axes[0].legend(fontsize=8)
    cd_min = np.array([r[2] for r in res], dtype=float)
    cd_max = np.array([r[3] for r in res], dtype=float)
    axes[1].fill_between(Re, cd_min, cd_max, color="#1b4f72", alpha=0.25, label="Cd band")
    axes[1].axhline(1.2, color="#b9770e", ls="--", label="example Cd=1.2")
    axes[1].set_xlabel("Re")
    axes[1].set_ylabel("Cd")
    axes[1].set_title("Cylinder Cd–Re envelope")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "strakeline_reference_st_cd.png", bbox_inches="tight")
    fig.savefig(FIG / "strakeline_reference_st_cd.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_flow_and_mask()
    meta_bc = fig_bc_conservation_frame()
    row = fig_oscillator_s3()
    fig_reference_s4()
    print("figures written to", FIG)
    print("bc/cons/frame meta", meta_bc)
    print(
        "oscillator",
        {k: row.get(k) for k in ("C_m", "C_v", "identifiable", "verdict") if row},
    )


if __name__ == "__main__":
    main()
