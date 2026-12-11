#!/usr/bin/env python3
"""2.10.0 Item 6 — gci() Celik 2008 dual packs + Table 1."""

from __future__ import annotations

import json
import sys
import time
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


def _g1() -> dict:
    """Match Celik Table 1 digits quoted from the ASME source."""
    rows = {}
    ok = True
    for key, ref in CELIK_2008_TABLE1.items():
        out = gci(ref["phi"], n_cells=ref["N"], dim=2, safety_factor=1.25)
        # Compare to paper digits (tolerances match quoted precision)
        checks = {
            "p": abs(out["p"] - ref["p"]) <= 0.02,
            "phi_ext21": abs(out["phi_ext21"] - ref["phi_ext21"]) <= 5e-3,
            "ea21": abs(out["ea21"] - ref["ea21"]) <= 5e-4,
            # Paper quotes percentages to one decimal place (e.g. 0.9%).
            "eext21": abs(out["eext21"] - ref["eext21"]) <= 1.5e-3,
            "GCI_fine21": abs(out["GCI_fine21"] - ref["GCI_fine21"]) <= 1.5e-3,
            "r21": abs(out["r21"] - ref["r21"]) <= 1e-3,
            "r32": abs(out["r32"] - ref["r32"]) <= 2e-3,
        }
        if key == "oscillatory_velocity":
            checks["verdict_osc"] = out["verdict"] == "Oscillatory"
        elif key == "monotonic_reattachment":
            checks["verdict_mon"] = out["verdict"] == "Monotonic"
        rows[key] = {
            "pass": all(checks.values()),
            "checks": checks,
            "computed": {
                "p": out["p"],
                "phi_ext21": out["phi_ext21"],
                "ea21": out["ea21"],
                "eext21": out["eext21"],
                "GCI_fine21": out["GCI_fine21"],
                "verdict": out["verdict"],
            },
            "paper": {
                "p": ref["p"],
                "phi_ext21": ref["phi_ext21"],
                "ea21": ref["ea21"],
                "eext21": ref["eext21"],
                "GCI_fine21": ref["GCI_fine21"],
            },
        }
        ok = ok and rows[key]["pass"]
    return {"pass": ok, "columns": rows}


def _synthetic(seed: int, kind: str) -> dict:
    rng = np.random.default_rng(seed)
    # Fine→coarse h
    h1 = 1.0
    r = 1.5 + 0.1 * ((seed % 5) / 4.0)
    h2 = r * h1
    h3 = r * h2
    if kind == "monotonic":
        p_star = 2.0
        phi_ext = 1.0
        # φ = φ_ext + A h^p
        A = 0.2
        phi = [phi_ext + A * (h**p_star) for h in (h1, h2, h3)]
        expect = "Monotonic"
        p_star_out = p_star
    elif kind == "oscillatory":
        phi = [1.0, 1.05, 0.98]
        out = gci(phi, h=[h1, h2, h3])
        return {"out": out, "expect": "Oscillatory", "p_star": None}
    else:
        # Near-zero ε21 → Not assessable; or tiny refinement → unphysical p → Divergent
        if seed % 2 == 0:
            out = gci([1.0, 1.0 + 1e-16, 1.5], h=[h1, h2, h3])
        else:
            out = gci([1.0, 1.5, 3.5], h=[h1, 1.01 * h1, 1.02 * h1])
        return {"out": out, "expect": ("Divergent", "Not assessable"), "p_star": None}
    out = gci(phi, h=[h1, h2, h3])
    return {"out": out, "expect": expect, "p_star": p_star_out}


def _pack(seeds, base: int) -> dict:
    g1 = _g1()
    kinds = ("monotonic", "oscillatory", "divergent")
    by = {k: [] for k in kinds}
    for i, s in enumerate(seeds):
        by[kinds[i % 3]].append(s)

    g2_ok = []
    for s in by["monotonic"]:
        row = _synthetic(s, "monotonic")
        out = row["out"]
        g2_ok.append(
            out["verdict"] == "Monotonic"
            and abs(out["p"] - row["p_star"]) <= 0.05
        )
    g3_ok = []
    for s in by["oscillatory"]:
        # Keep ε32/ε21 < 0 under mild seed jitter
        rng = np.random.default_rng(s)
        d = 0.002 * abs(rng.normal())
        phi = [1.0, 1.05 + d, 0.98 - d]
        out = gci(phi, h=[1.0, 1.5, 2.25])
        g3_ok.append(out["verdict"] == "Oscillatory")
    g4_ok = []
    for s in by["divergent"]:
        row = _synthetic(s, "divergent")
        out = row["out"]
        g4_ok.append(out["verdict"] in row["expect"] and out["verdict"] != "Monotonic")

    criteria = {
        "G1": g1,
        "G2": {"pass": float(np.mean(g2_ok)) >= 0.95 if g2_ok else False, "rate": float(np.mean(g2_ok)) if g2_ok else 0.0},
        "G3": {"pass": float(np.mean(g3_ok)) >= 0.95 if g3_ok else False, "rate": float(np.mean(g3_ok)) if g3_ok else 0.0},
        "G4": {"pass": float(np.mean(g4_ok)) >= 0.95 if g4_ok else False, "rate": float(np.mean(g4_ok)) if g4_ok else 0.0},
    }
    ship = all(
        (criteria["G1"]["pass"], criteria["G2"]["pass"], criteria["G3"]["pass"], criteria["G4"]["pass"])
    )
    return {"criteria": criteria, "go_no_go": "SHIP" if ship else "DROP"}


def main():
    t0 = time.time()
    import subprocess

    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    primary = _pack(PRIMARY, 6301)
    confirm = _pack(CONFIRM, 6331)
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "primary": primary,
        "confirmation": confirm,
        "go_no_go": "SHIP" if ship else "DROP",
        "elapsed_s": time.time() - t0,
        "celik_table1_source": "ASME J. Fluids Eng. 130, 078001 (2008) doi:10.1115/1.2960953 Table 1",
    }
    (OUT / "_item6_210_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    labels = ["G1", "G2", "G3", "G4"]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(6.2, 3.3), dpi=160)
    ax.bar(x - 0.18, [1 if primary["criteria"][k]["pass"] else 0 for k in labels], 0.36, label="G-A", color="#2c5f7c")
    ax.bar(x + 0.18, [1 if confirm["criteria"][k]["pass"] else 0 for k in labels], 0.36, label="G-B", color="#b86b3d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("2.10.0 Item 6 — Celik GCI")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "item6_gci_gates.png")
    fig.savefig(FIG / "item6_gci_gates.pdf")
    plt.close(fig)
    print(json.dumps({"go_no_go": metrics["go_no_go"], "primary_G1": primary["criteria"]["G1"], "G2": primary["criteria"]["G2"], "G3": primary["criteria"]["G3"], "G4": primary["criteria"]["G4"]}, indent=2, default=float))
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
