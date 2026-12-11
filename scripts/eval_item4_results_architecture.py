#!/usr/bin/env python3
"""2.10.0 Item 4 — results architecture dual packs A/B (deterministic)."""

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
import jax.numpy as jnp
import numpy as np

from moju.monitor import (
    PROFILE_CHECK_SETS,
    REPORT_SCHEMA_VERSION,
    ResidualEngine,
    audit,
    report_json_schema,
    resolve_profile,
    write_report_card,
)

OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.10.0"
FIG.mkdir(parents=True, exist_ok=True)


def _fixture(pack: str):
    n = 32 if pack == "A" else 40
    x = jnp.linspace(0.0, 1.0, n)
    nu = 0.01
    u = jnp.sin(jnp.pi * x)
    state = {
        "x": x,
        "u": u,
        "u_t": -nu * (jnp.pi**2) * jnp.sin(jnp.pi * x),
        "u_grad": (jnp.pi * jnp.cos(jnp.pi * x))[..., None],
        "u_laplacian": -(jnp.pi**2) * jnp.sin(jnp.pi * x),
        "re": 1.0 / nu,
        "U": 1.0,
        "L": 1.0,
    }
    eng = ResidualEngine(
        laws=[
            {
                "name": "burgers_equation",
                "state_map": {
                    "u": "u",
                    "u_t": "u_t",
                    "u_grad": "u_grad",
                    "u_laplacian": "u_laplacian",
                    "re": "re",
                    "U": "U",
                    "L": "L",
                },
            }
        ],
        constants={"U": 1.0, "L": 1.0},
        law_implied_audits=True,
    )
    return eng, state


def _core(report):
    return {
        "overall": report.get("overall_admissibility_score"),
        "level": report.get("overall_admissibility_level"),
        "per_category": dict(report.get("per_category") or {}),
    }


def _run_pack(pack: str) -> dict:
    eng, state = _fixture(pack)
    res = eng.compute_residuals(state, run_mode="eval")
    r_core = audit(eng.log, last_residual_dict=res)
    r_cons = audit(eng.log, last_residual_dict=res, profile="consistency")
    r_full = audit(eng.log, last_residual_dict=res, profile="full")

    # R1
    r1 = _core(r_core) == _core(r_cons) == _core(r_full) and r_core["profile"] == "core"

    # R2
    try:
        import jsonschema

        schema = report_json_schema()
        assert schema["properties"]["schema_version"]["const"] == "2.2"

        def j(o):
            if isinstance(o, dict):
                return {k: j(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [j(v) for v in o]
            if isinstance(o, (np.ndarray, jnp.ndarray)):
                return np.asarray(o).tolist()
            if isinstance(o, (bool, np.bool_)):
                return bool(o)
            if isinstance(o, (np.floating, float)):
                return float(o)
            if isinstance(o, (np.integer, int)):
                return int(o)
            if o is None or isinstance(o, str):
                return o
            return str(o)

        payload = j(r_full)
        jsonschema.validate(payload, schema)
        r2 = True
    except Exception as exc:  # noqa: BLE001
        r2 = False
        payload = {"error": str(exc)}

    # R3
    r3 = (
        resolve_profile(None)[0] == "core"
        and set(PROFILE_CHECK_SETS["consistency"])
        == {
            "boundary",
            "initial_condition",
            "conservation",
            "force_field",
            "oscillator",
            "frame",
            "interface_energy",
        }
        and "statistical_convergence" in PROFILE_CHECK_SETS["credibility"]
        and PROFILE_CHECK_SETS["fsi"]
        == {"oscillator", "force_field", "frame", "interface_energy"}
    )

    # R4
    try:
        reloaded = json.loads(json.dumps(payload if r2 else j(r_core)))
        import jsonschema

        jsonschema.validate(reloaded, report_json_schema())
        r4 = _core(reloaded) == _core(r_full if r2 else r_core)
    except Exception:  # noqa: BLE001
        r4 = False

    # R5
    card_dir = OUT / f"_item4_pack_{pack}_cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    html_p = write_report_card(r_cons, card_dir / "card.html", fmt="html")
    md_p = write_report_card(r_cons, card_dir / "card.md", fmt="md")
    html = html_p.read_text()
    md = md_p.read_text()
    r5 = ("Overall admissibility" in html and "Check panel" in html
          and "Overall admissibility" in md and "Checks by layer" in md)

    criteria = {
        "R1": {"pass": bool(r1)},
        "R2": {"pass": bool(r2), "schema_version": REPORT_SCHEMA_VERSION},
        "R3": {"pass": bool(r3)},
        "R4": {"pass": bool(r4)},
        "R5": {"pass": bool(r5), "html_bytes": len(html), "md_bytes": len(md)},
    }
    ship = all(c["pass"] for c in criteria.values())
    return {
        "pack": pack,
        "criteria": criteria,
        "go_no_go": "SHIP" if ship else "DROP",
        "core_score": r_core.get("overall_admissibility_score"),
        "n_checks_core": len(r_core.get("checks") or []),
        "n_checks_full": len(r_full.get("checks") or []),
    }


def main():
    t0 = time.time()
    import subprocess

    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    primary = _run_pack("A")
    confirm = _run_pack("B")
    ship = primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
    metrics = {
        "code_sha": code_sha,
        "primary": primary,
        "confirmation": confirm,
        "go_no_go": "SHIP" if ship else "DROP",
        "elapsed_s": time.time() - t0,
    }
    (OUT / "_item4_210_metrics.json").write_text(json.dumps(metrics, indent=2))
    labels = ["R1", "R2", "R3", "R4", "R5"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=160)
    ax.bar(x - 0.18, [1 if primary["criteria"][k]["pass"] else 0 for k in labels], 0.36, label="pack A", color="#2c5f7c")
    ax.bar(x + 0.18, [1 if confirm["criteria"][k]["pass"] else 0 for k in labels], 0.36, label="pack B", color="#b86b3d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("2.10.0 Item 4 — results architecture")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "item4_results_architecture_gates.png")
    fig.savefig(FIG / "item4_results_architecture_gates.pdf")
    plt.close(fig)
    print(json.dumps({"go_no_go": metrics["go_no_go"], "primary": primary, "confirmation": confirm}, indent=2))
    return 0 if ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
