#!/usr/bin/env python3
"""2.10.0 Item 6 — gci() gate (amendment 6-R)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moju.monitor.gci import CELIK_2008_TABLE1, gci

OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.10.0"
FIG.mkdir(parents=True, exist_ok=True)

PRIMARY = list(range(6301, 6331))
CONFIRM = list(range(6331, 6361))

# Half last printed digit (amendment 6-R)
TOL = {
    "p": 0.005,
    "phi_ext21": 5e-5,
    "ea21": 5e-4,
    "eext21": 5e-4,
    "GCI_fine21": 5e-4,
    "r21": 0.05,
    "r32": 5e-4,
}

# NPARC / NASA GRC spatconv example (independent; registered before run)
NPARC_PR = {
    "phi": (0.97050, 0.96854, 0.96178),
    "h": (1.0, 2.0, 4.0),
    "p": 1.786170,
    "phi_ext21": 0.97130,
    "GCI_fine21": 0.00103083,
    "tol_p": 5e-4,
    "tol_phi_ext": 5e-6,
    "tol_gci": 5e-7,
}


def _g1() -> dict:
    rows = {}
    ok = True
    for key, ref in CELIK_2008_TABLE1.items():
        out = gci(ref["phi"], n_cells=ref["N"], dim=2, safety_factor=1.25)
        checks = {
            "p": abs(out["p"] - ref["p"]) <= TOL["p"],
            "phi_ext21": abs(out["phi_ext21"] - ref["phi_ext21"]) <= TOL["phi_ext21"],
            "ea21": abs(out["ea21"] - ref["ea21"]) <= TOL["ea21"],
            "eext21": abs(out["eext21"] - ref["eext21"]) <= TOL["eext21"],
            "GCI_fine21": abs(out["GCI_fine21"] - ref["GCI_fine21"]) <= TOL["GCI_fine21"],
            "r21": abs(out["r21"] - ref["r21"]) <= TOL["r21"],
            "r32": abs(out["r32"] - ref["r32"]) <= TOL["r32"],
        }
        if key == "oscillatory_velocity":
            checks["verdict_osc"] = out["verdict"] == "Oscillatory"
        elif key == "monotonic_reattachment":
            checks["verdict_mon"] = out["verdict"] == "Monotonic"
        rows[key] = {
            "pass": all(checks.values()),
            "checks": {k: bool(v) for k, v in checks.items()},
            "computed": {
                "p": out["p"],
                "phi_ext21": out.get("phi_ext21"),
                "ea21": out.get("ea21"),
                "eext21": out.get("eext21"),
                "GCI_fine21": out.get("GCI_fine21"),
                "verdict": out["verdict"],
            },
        }
        ok = ok and rows[key]["pass"]
    return {"pass": ok, "columns": rows}


def _independent() -> dict:
    ref = NPARC_PR
    out = gci(ref["phi"], h=ref["h"], safety_factor=1.25)
    checks = {
        "verdict_mon": out["verdict"] == "Monotonic",
        "p": abs(out["p"] - ref["p"]) <= ref["tol_p"],
        "phi_ext21": abs(out["phi_ext21"] - ref["phi_ext21"]) <= ref["tol_phi_ext"],
        "GCI_fine21": abs(out["GCI_fine21"] - ref["GCI_fine21"]) <= ref["tol_gci"],
    }
    return {
        "pass": all(checks.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "computed": {
            "p": out["p"],
            "phi_ext21": out.get("phi_ext21"),
            "GCI_fine21": out.get("GCI_fine21"),
            "verdict": out["verdict"],
        },
        "source": "NPARC/NASA GRC spatconv tutorial",
    }


def _synthetic(seed: int, kind: str) -> dict:
    rng = np.random.default_rng(seed)
    h1 = 1.0
    r = 1.5 + 0.1 * ((seed % 5) / 4.0)
    h2 = r * h1
    h3 = r * h2
    if kind == "monotonic":
        p_star = 2.0
        phi_ext = 1.0
        A = 0.2
        phi = [phi_ext + A * (h**p_star) for h in (h1, h2, h3)]
        out = gci(phi, h=[h1, h2, h3])
        return {"out": out, "expect": "Monotonic", "p_star": p_star}
    if kind == "oscillatory":
        phi = np.array([1.0, 1.05, 0.98], dtype=float)
        # amplitude-preserving jitter (6-R current G3)
        jitter = 0.002 * np.abs(rng.normal(size=3))
        signs = np.array([1.0, -1.0, 1.0])  # keep oscillatory sign pattern
        phi = phi + signs * jitter
        out = gci(phi, h=[h1, h2, h3])
        return {"out": out, "expect": "Oscillatory", "p_star": None}
    # G4 divergent / not assessable
    if seed % 2 == 0:
        out = gci([1.0, 1.0 + 1e-16, 1.5], h=[h1, h2, h3])
    else:
        out = gci([1.0, 1.5, 3.5], h=[h1, 1.01 * h1, 1.02 * h1])
    return {"out": out, "expect": ("Divergent", "Not assessable"), "p_star": None}


def _pack(seeds, base: int) -> dict:
    g1 = _g1()
    g_ind = _independent()
    kinds = ("monotonic", "oscillatory", "divergent")
    by = {k: [] for k in kinds}
    for i, s in enumerate(seeds):
        by[kinds[i % 3]].append(s)

    g2_ok = []
    for s in by["monotonic"]:
        row = _synthetic(s, "monotonic")
        out = row["out"]
        g2_ok.append(out["verdict"] == "Monotonic" and abs(out["p"] - row["p_star"]) <= 0.05)
    g3_ok = []
    for s in by["oscillatory"]:
        row = _synthetic(s, "oscillatory")
        g3_ok.append(row["out"]["verdict"] == "Oscillatory")
    g4_ok = []
    for s in by["divergent"]:
        row = _synthetic(s, "divergent")
        g4_ok.append(row["out"]["verdict"] in row["expect"])

    criteria = {
        "G1": g1,
        "G_ind": g_ind,
        "G2": {"pass": float(np.mean(g2_ok)) >= 0.95 if g2_ok else False, "rate": float(np.mean(g2_ok)) if g2_ok else 0.0},
        "G3": {"pass": float(np.mean(g3_ok)) >= 0.95 if g3_ok else False, "rate": float(np.mean(g3_ok)) if g3_ok else 0.0},
        "G4": {"pass": float(np.mean(g4_ok)) >= 0.95 if g4_ok else False, "rate": float(np.mean(g4_ok)) if g4_ok else 0.0},
    }
    # SHIP requires Celik Table 1 AND independent example AND G2–G4
    ship = g1["pass"] and g_ind["pass"] and all(
        criteria[k]["pass"] for k in ("G2", "G3", "G4")
    )
    return {"criteria": criteria, "go_no_go": "SHIP" if ship else "DROP"}


def main():
    t0 = time.time()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    started = datetime.now(timezone.utc).isoformat()
    primary = _pack(PRIMARY, 6301)
    confirm = _pack(CONFIRM, 6331)
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "amendment": "6-R",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": time.time() - t0,
        "tol_half_digit": TOL,
        "independent": NPARC_PR,
        "primary": primary,
        "confirmation": confirm,
        "go_no_go": "SHIP" if ship else "DROP",
        "celik_table1_source": "Celik et al., J. Fluids Eng. 130, 078001 (2008), Table 1",
    }
    (OUT / "_item6_210_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    labels = ["G1", "G_ind", "G2", "G3", "G4"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)
    ax.bar(
        x - 0.18,
        [1 if primary["criteria"][k]["pass"] else 0 for k in labels],
        0.36,
        label="primary",
        color="#2c5f7c",
    )
    ax.bar(
        x + 0.18,
        [1 if confirm["criteria"][k]["pass"] else 0 for k in labels],
        0.36,
        label="confirmation",
        color="#b86b3d",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("2.10.0 Item 6 — gci (6-R)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "item6_gci_gates.png")
    fig.savefig(FIG / "item6_gci_gates.pdf")
    plt.close(fig)
    print(
        json.dumps(
            {
                "go_no_go": metrics["go_no_go"],
                "code_sha": code_sha,
                "primary": {k: primary["criteria"][k].get("pass", primary["criteria"][k]) for k in labels},
                "G1_detail": primary["criteria"]["G1"],
                "G_ind": primary["criteria"]["G_ind"],
            },
            indent=2,
            default=float,
        )
    )
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
