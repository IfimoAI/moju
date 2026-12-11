#!/usr/bin/env python3
"""2.10.0 Item 7 — InterfaceEnergySpec gate (amendment 7-S).

Gating: structural default on seeds 9001–9900 / 10001–10900.
Registered columns are reported for information only.
"""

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
from scipy.stats import beta

from moju.monitor import InterfaceEnergySpec, ResidualEngine, audit
from moju.monitor.interface_energy import TAU_E

OUT = ROOT / "docs" / "design"
FIG = OUT / "figures_2.10.0"
FIG.mkdir(parents=True, exist_ok=True)

# Amendment 7-S ranges
PRIMARY_BASE = 9001
CONFIRM_BASE = 10001
BLOCKS = {
    "FD": (0, 150),
    "FORCED": (150, 300),
    "ZD": (300, 450),
    "NOISE": (450, 600),
    "INJ": (600, 750),
    "AAM": (750, 900),
}

NT = 2048
DT = 1.0 / 256.0
M, C, K = 1.0, 0.2, 40.0
MA = 2.0
COLOUR_SIG = (
    ("white", 1e-4),
    ("white", 1e-3),
    ("pink", 1e-4),
    ("pink", 1e-3),
)
INJ_MULT = (0.5, 1.0, 2.0, 3.0, 5.0)


def _cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def _cp_lower(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return float("nan")
    if k <= 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


def _seeds(base: int, cls: str) -> list[int]:
    a, b = BLOCKS[cls]
    return list(range(base + a, base + b))


def _colour_sig(seed: int, base: int) -> tuple[str, float]:
    return COLOUR_SIG[(seed - base) % 4]


def _motion(seed: int, kind: str) -> np.ndarray:
    t = np.arange(NT) * DT
    w0 = np.sqrt(K / M)
    if kind == "FD":
        return np.exp(-0.05 * t) * np.cos(w0 * t)
    if kind == "ZD":
        return 0.05 * np.cos(w0 * t)
    if kind == "FORCED":
        return 0.05 * np.sin(0.7 * w0 * t)
    return 0.05 * np.sin(w0 * t)


def _force_consistent(y: np.ndarray, c: float = C) -> np.ndarray:
    ydot = np.gradient(y, DT)
    yddot = np.gradient(ydot, DT)
    return M * yddot + c * ydot + K * y


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(size=n)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], freqs[1]))
    return np.fft.irfft(np.fft.rfft(w) * scale, n=n)


def fixture(seed: int, base: int, cls: str) -> dict:
    colour, sig = _colour_sig(seed, base)
    if cls == "FD":
        y = _motion(seed, "FD")
        return {"class": cls, "y": y, "F": _force_consistent(y), "kw": {}, "colour": colour, "sig": sig}
    if cls == "FORCED":
        y = _motion(seed, "FORCED")
        return {"class": cls, "y": y, "F": _force_consistent(y), "kw": {}, "colour": colour, "sig": sig}
    if cls == "ZD":
        y = _motion(seed, "ZD")
        return {"class": cls, "y": y, "F": _force_consistent(y, c=0.0), "kw": {}, "c": 0.0, "colour": colour, "sig": sig}
    if cls == "NOISE":
        y = _motion(seed, "FORCED")
        F = _force_consistent(y)
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=F.shape) if colour == "white" else _pink_noise(F.size, rng)
        F = F + sig * float(np.std(F) + 1e-12) * noise
        return {"class": cls, "y": y, "F": F, "kw": {}, "colour": colour, "sig": sig}
    if cls == "INJ":
        y = _motion(seed, "FORCED")
        F = _force_consistent(y)
        mult = INJ_MULT[(seed - (base + BLOCKS["INJ"][0])) % 5]
        ydot = np.gradient(y, DT)
        yddot = np.gradient(ydot, DT)
        F_s = M * yddot + C * ydot + K * y
        T = abs(DT * (y.size - 1))
        E_scale = max(
            float(np.sqrt(np.mean((F_s * ydot) ** 2)) * T),
            0.5 * K * float(np.mean(y**2)),
            1e-12,
        )
        target = mult * TAU_E * E_scale
        den = float(np.trapezoid(ydot**2, dx=DT) if hasattr(np, "trapezoid") else np.trapz(ydot**2, dx=DT))
        alpha = target / (den + 1e-30)
        F = F + alpha * ydot
        return {"class": cls, "y": y, "F": F, "kw": {}, "mult": mult, "colour": colour, "sig": sig}
    if cls == "AAM":
        y = _motion(seed, "FD")
        F_phys = _force_consistent(y)
        yddot = np.gradient(np.gradient(y, DT), DT)
        return {
            "class": cls,
            "y": y,
            "F": F_phys - MA * yddot,
            "F_phys": F_phys,
            "kw": {},
            "colour": colour,
            "sig": sig,
        }
    raise ValueError(cls)


def run_fx(fx: dict, scale: str) -> dict:
    if fx.get("no_spec"):
        eng = ResidualEngine(laws=[])
        res = eng.compute_residuals(
            {"y": fx["y"], "F": fx["F"], "ht": DT}, run_mode="eval", weighted_norms=False
        )
        return audit(eng.log, last_residual_dict=res)
    c = fx.get("c", C)
    spec = InterfaceEnergySpec(
        y=fx["y"], F_fluid=fx["F"], m=M, c=c, k=K, dt=DT, scale=scale, **(fx.get("kw") or {})
    )
    eng = ResidualEngine(laws=[], interface_energy_specs=[spec])
    res = eng.compute_residuals(
        {"y": fx["y"], "F": fx["F"], "ht": DT}, run_mode="eval", weighted_norms=False
    )
    return audit(eng.log, last_residual_dict=res)["interface_energy_reports"][0]


def _eval_set(base: int, scale: str) -> dict:
    e2 = {}
    for cls in ("FD", "FORCED", "ZD", "NOISE"):
        flags = []
        for s in _seeds(base, cls):
            flags.append(run_fx(fixture(s, base, cls), scale)["verdict"] == "Flag")
        k = int(sum(flags))
        n = len(flags)
        far = k / n if n else 1.0
        e2[cls] = {
            "n": n,
            "flags": k,
            "far": far,
            "cp95_upper": _cp_upper(k, n),
            "pass": n >= 150 and far <= 0.02,
        }
    e2_pass = all(v["pass"] for v in e2.values())

    inj_hi = []
    for s in _seeds(base, "INJ"):
        fx = fixture(s, base, "INJ")
        if fx["mult"] >= 3.0:
            inj_hi.append(run_fx(fx, scale)["verdict"] == "Flag")
    k1, n1 = int(sum(inj_hi)), len(inj_hi)
    e1_rate = k1 / n1 if n1 else 0.0
    e1 = {
        "n": n1,
        "detection_rate": e1_rate,
        "cp95_lower": _cp_lower(k1, n1),
        "pass": e1_rate >= 0.95,
    }

    zd = [run_fx(fixture(s, base, "ZD"), scale)["verdict"] == "Pass" for s in _seeds(base, "ZD")]
    k3, n3 = int(sum(zd)), len(zd)
    e3_rate = k3 / n3 if n3 else 0.0
    e3 = {
        "n": n3,
        "pass_rate": e3_rate,
        "cp95_lower": _cp_lower(k3, n3),
        "pass": e3_rate >= 0.95,
    }

    e4_ok = True
    for s in list(range(base + 600, base + 900, 30))[:10]:
        y = _motion(s, "FD")
        F = _force_consistent(y)
        rep = run_fx({"y": y, "F": F, "no_spec": True}, scale)
        e4_ok = e4_ok and ("interface_energy_reports" not in rep)

    aam_flag, aam_pass = [], []
    for s in _seeds(base, "AAM"):
        fx = fixture(s, base, "AAM")
        aam_flag.append(run_fx(fx, scale)["verdict"] == "Flag")
        fx_ok = dict(fx)
        fx_ok["F"] = fx["F_phys"]
        aam_pass.append(run_fx(fx_ok, scale)["verdict"] == "Pass")
    kf, nf = int(sum(aam_flag)), len(aam_flag)
    kp, np_ = int(sum(aam_pass)), len(aam_pass)
    fr, pr = (kf / nf if nf else 0.0), (kp / np_ if np_ else 0.0)
    e5 = {
        "n": nf,
        "aam_flag_rate": fr,
        "aam_flag_cp95_lower": _cp_lower(kf, nf),
        "phys_pass_rate": pr,
        "phys_pass_cp95_lower": _cp_lower(kp, np_),
        "pass": fr >= 0.95 and pr >= 0.95,
    }

    criteria = {
        "E1": e1,
        "E2": {"pass": e2_pass, "per_class": e2},
        "E3": e3,
        "E4": {"pass": e4_ok},
        "E5": e5,
    }
    ship = all(c["pass"] for c in criteria.values())
    return {"criteria": criteria, "go_no_go": "SHIP" if ship else "DROP", "scale": scale, "base": base}


def main():
    t0 = time.time()
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    started = datetime.now(timezone.utc).isoformat()

    results = {}
    for scale in ("structural", "registered"):
        primary = _eval_set(PRIMARY_BASE, scale)
        confirm = _eval_set(CONFIRM_BASE, scale)
        results[scale] = {
            "primary": primary,
            "confirmation": confirm,
            "go_no_go": "SHIP"
            if primary["go_no_go"] == "SHIP" and confirm["go_no_go"] == "SHIP"
            else "DROP",
        }

    # Gating: structural only
    gate = results["structural"]["go_no_go"]
    decision = {
        "status": gate,
        "default_scale": "structural",
        "gating": "structural",
        "registered_info_only": results["registered"]["go_no_go"],
        "note": (
            "SHIP under 7-S structural default"
            if gate == "SHIP"
            else "DROP Item 7 from 2.10.0 (structural failed; no retune)"
        ),
    }
    metrics = {
        "code_sha": code_sha,
        "plan_sha": "430431a",
        "amendment": "7-S",
        "tau_E": TAU_E,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": time.time() - t0,
        "seeds": {
            "primary": "9001–9900",
            "confirmation": "10001–10900",
            "bases": [PRIMARY_BASE, CONFIRM_BASE],
        },
        "structural": results["structural"],
        "registered": results["registered"],
        "decision": decision,
    }
    (OUT / "_item7_210_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=160, sharey=True)
    classes = ["FD", "FORCED", "ZD", "NOISE"]
    x = np.arange(len(classes))
    for ax, scale, title in zip(
        axes,
        ("structural", "registered"),
        ("structural (gating)", "registered (info only)"),
    ):
        for offset, set_name, color in ((-0.18, "primary", "#2c5f7c"), (0.18, "confirmation", "#b86b3d")):
            far = [results[scale][set_name]["criteria"]["E2"]["per_class"][c]["far"] for c in classes]
            up = [results[scale][set_name]["criteria"]["E2"]["per_class"][c]["cp95_upper"] for c in classes]
            ax.bar(x + offset, far, 0.36, label=set_name, color=color)
            ax.errorbar(
                x + offset,
                far,
                yerr=[np.zeros(len(classes)), np.array(up) - np.array(far)],
                fmt="none",
                ecolor="black",
                capsize=2,
                linewidth=0.8,
            )
        ax.axhline(0.02, color="#444", ls="--", lw=0.9, label="FAR ≤ 0.02")
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.set_ylim(0, max(0.05, ax.get_ylim()[1]))
        ax.set_title(title)
        ax.set_ylabel("false-alarm rate")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("2.10.0 Item 7 — E2 FAR by class (7-S seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "item7_interface_energy_gates.png", bbox_inches="tight")
    fig.savefig(FIG / "item7_interface_energy_gates.pdf", bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({"decision": decision, "code_sha": code_sha}, indent=2, default=float))
    print(
        json.dumps(
            {
                "structural_primary": results["structural"]["primary"]["criteria"],
                "structural_confirmation": results["structural"]["confirmation"]["criteria"],
                "registered_primary_E5": results["registered"]["primary"]["criteria"]["E5"],
            },
            indent=2,
            default=float,
        )
    )
    return 0 if gate == "SHIP" else 1


if __name__ == "__main__":
    raise SystemExit(main())
