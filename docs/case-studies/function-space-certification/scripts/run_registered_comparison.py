#!/usr/bin/env python3
"""Comparison registered after the reproduction gate closed.

Protocol: docs/case-studies/function-space-certification/PLAN.md,
section "Comparison registered after the gate closed".
The allowances and the interval are the frozen values in that section.
This script does not retune them.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

CERT_ROOT = Path(
    "/Users/abiodunolaoye/Documents/Projects/AI/Physics AI/function-space-certification-no"
)
CASE_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = CASE_DIR / "results" / "registered_comparison.json"
SUMMARY = CASE_DIR / "results" / "upstream_summary.json"

sys.path.insert(0, str(CERT_ROOT))

from lean_no.certify import certify  # noqa: E402
from lean_no.domain import FourierGrid  # noqa: E402
from lean_no.methods import Method  # noqa: E402
from lean_no.models import load_fno  # noqa: E402

LINF_LOWER = 0.11043074156049443
LINF_UPPER = 0.1104413443254636
L2_UPPER = 0.055146223677556644
AMPLITUDE_CUTOFF = 1e-12
USUAL = 64
DENSE = 65536
RESOLUTIONS = (64, 256, 1024, 4096)

# Frozen in PLAN.md before this comparison.
ALLOWANCE = {
    64: {
        "full": 1.1357117624369001e-02,
        "interior": 1.6579733770057280e-04,
        "sampling": 8.18704844839316e-03,
    },
    256: {
        "full": 4.4363762923956203e-05,
        "interior": 6.4764807076934186e-07,
        "sampling": 5.116905280245725e-04,
    },
    1024: {
        "full": 1.7365120915841016e-07,
        "interior": 2.5654013001133641e-09,
        "sampling": 3.198065800153578e-05,
    },
    4096: {
        "full": 6.3624888230746156e-09,
        "interior": 5.7843747755852541e-10,
        "sampling": 1.9987911250959863e-06,
    },
    65536: {
        "full": 1.4555012868692725e-06,
        "interior": 1.4555012780479521e-07,
        "sampling": 7.807777832406197e-09,
    },
}


def forcing_values(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.5 * torch.cos(4 * math.pi * x)


def grid_nodes(count: int) -> torch.Tensor:
    return torch.arange(count, dtype=torch.float64) / count


def midpoint(form) -> torch.Tensor:
    if hasattr(form, "actual"):
        interval = form.actual
        lower, upper = interval.lower, interval.upper
    else:
        lower, upper = form.lower, form.upper
    return ((lower + upper) / 2).detach().real.cpu().reshape(-1)


def sample_output(enclosure, x: torch.Tensor, batch: int = 8192) -> torch.Tensor:
    parts = []
    for start in range(0, int(x.numel()), batch):
        chunk = x[start : start + batch].reshape(-1, 1)
        forms = enclosure.enclose(chunk, torch.zeros_like(chunk), values_only=True)
        parts.append(midpoint(forms[0]))
    return torch.cat(parts)


def spectral_second(values: torch.Tensor) -> torch.Tensor:
    """Second derivative of the trigonometric polynomial retained in the plan."""
    count = int(values.numel())
    spectrum = torch.fft.rfft(values)
    amplitude = spectrum.abs() / count
    kept = spectrum.clone()
    kept[amplitude <= AMPLITUDE_CUTOFF] = 0
    wavenumber = 2 * math.pi * torch.arange(kept.numel(), dtype=torch.float64)
    return torch.fft.irfft(kept * (1j * wavenumber) ** 2, n=count)


def rectangle_l2(residual: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(residual.square())).item())


def distance_to_interval(value: float, lower: float, upper: float) -> float:
    if lower <= value <= upper:
        return 0.0
    return float(min(abs(value - lower), abs(value - upper)))


def side_of_interval(value: float, lower: float, upper: float) -> str:
    if value < lower:
        return "below"
    if value > upper:
        return "above"
    return "inside"


class MojuAudit:
    """Moju's standard Poisson audit, as registered in the plan."""

    def __init__(self) -> None:
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from moju.monitor import ResidualEngine, audit
        from moju.monitor.path_b_derivatives import PathBGridConfig

        self.jnp = jnp
        self.audit = audit
        self.engine = ResidualEngine(
            constants={"epsilon": 1.0},
            laws=[{"name": "poisson_equation"}],
            law_implied_audits=True,
        )
        self.fd_config = PathBGridConfig(
            spatial_dimension=1,
            fd_order=4,
            periodic=False,
            diff_method="fd",
            boundary_closure="matching",
        )

    def run(self, x: torch.Tensor, phi: torch.Tensor, source: torch.Tensor) -> dict:
        jnp = self.jnp
        state = {
            "x": jnp.asarray(x, dtype=jnp.float64),
            "phi": jnp.asarray(phi, dtype=jnp.float64),
            "source": jnp.asarray(source, dtype=jnp.float64),
        }
        self.engine._log.clear()
        self.engine._index = 0
        residuals = self.engine.compute_residuals(
            state,
            run_mode="training",
            auto_path_b_derivatives=self.fd_config,
            fill_law_fd=True,
        )
        report = self.audit(self.engine.log)
        rho = torch.tensor(
            residuals["laws"]["poisson_equation"], dtype=torch.float64
        ).reshape(-1)
        key = report["per_key"]["laws/poisson_equation"]
        worst = int(torch.argmax(rho.abs()).item())
        rms = key.get("rms")
        r_norm = key.get("r_norm")
        scale_k = None
        if rms is not None and r_norm not in (None, 0, 0.0):
            scale_k = float(rms) / float(r_norm)
        return {
            "residual": rho,
            "max_abs": float(rho.abs().max().item()),
            "l2": rectangle_l2(rho),
            "x_worst": float(x[worst]),
            "index_worst": worst,
            "tier": report["overall_admissibility_level"],
            "score": float(report["overall_admissibility_score"]),
            "scale_k": scale_k,
            "scale_source": key.get("scale_source"),
            "rms": None if rms is None else float(rms),
            "law_tier": key.get("admissibility_level"),
        }


def exact_residual(u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return spectral_second(u) + forcing_values(x)


def summarise_exact(rho: torch.Tensor, x: torch.Tensor) -> dict:
    worst = int(torch.argmax(rho.abs()).item())
    linf = float(rho.abs().max().item())
    l2 = rectangle_l2(rho)
    return {
        "method": "spectral differentiation of modes with amplitude above 1e-12",
        "grid": int(x.numel()),
        "linf": linf,
        "l2": l2,
        "x_worst": float(x[worst]),
        "index_worst": worst,
        "interval_distance": distance_to_interval(linf, LINF_LOWER, LINF_UPPER),
        "interval_side": side_of_interval(linf, LINF_LOWER, LINF_UPPER),
        "l2_excess": max(0.0, l2 - L2_UPPER),
        "inside_linf_interval": LINF_LOWER <= linf <= LINF_UPPER,
        "l2_within_upper": l2 <= L2_UPPER,
    }


def nodewise(moju_rho: torch.Tensor, exact_rho: torch.Tensor) -> dict:
    gap = (moju_rho - exact_rho).abs()
    interior = gap[2:-2]
    return {
        "full": float(gap.max().item()),
        "interior": float(interior.max().item()) if interior.numel() else None,
        "full_index": int(torch.argmax(gap).item()),
    }


def moju_against_certificate(audit: dict, count: int) -> dict:
    allowance = ALLOWANCE[count]
    distance = distance_to_interval(audit["max_abs"], LINF_LOWER, LINF_UPPER)
    l2_excess = max(0.0, audit["l2"] - L2_UPPER)
    explained = allowance["full"] + allowance["sampling"]
    return {
        "grid": count,
        "method": "Moju order-4 finite difference, periodic=False, fill_law_fd=True",
        "linf": audit["max_abs"],
        "l2": audit["l2"],
        "x_worst": audit["x_worst"],
        "index_worst": audit["index_worst"],
        "tier": audit["tier"],
        "score": audit["score"],
        "scale_k": audit["scale_k"],
        "rms": audit["rms"],
        "interval_distance": distance,
        "interval_side": side_of_interval(audit["max_abs"], LINF_LOWER, LINF_UPPER),
        "l2_excess": l2_excess,
        "allowance_full": allowance["full"],
        "allowance_interior": allowance["interior"],
        "sampling_bound": allowance["sampling"],
        "interval_distance_within_allowance": distance <= explained,
        "l2_excess_within_allowance": l2_excess <= explained,
    }


def coverage(usual: dict, dense: dict, usual_x: torch.Tensor) -> dict:
    ratio = None if dense["linf"] == 0 else usual["linf"] / dense["linf"]
    distance = float(torch.min(torch.abs(usual_x - dense["x_worst"])).item())
    return {
        "usual_over_dense_max": ratio,
        "dense_x_worst": dense["x_worst"],
        "distance_to_nearest_usual_node": distance,
        "usual_x_worst": usual["x_worst"],
    }


def anchor_matches(summary: dict) -> bool:
    lower, upper = summary["residual_linf_interval"]
    return (
        float(lower) == LINF_LOWER
        and float(upper) == LINF_UPPER
        and float(summary["residual_l2_upper"]) == L2_UPPER
        and summary["checkpoint_sha256"]
        == "8e9f90701bbba22f3677955185389d34befcc9a72e7650df8ab8d242bc1d02d6"
        and int(summary["resolution"][0]) == 2**25
        and summary["roundoff_enclosed"] is False
    )


def main() -> int:
    summary = json.loads(SUMMARY.read_text())
    if not anchor_matches(summary):
        payload = {"stage": "anchor", "error": "saved certificate does not match the plan"}
        OUT_PATH.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return 2

    device = torch.device("cpu")
    model = load_fno(
        str(CERT_ROOT / "models/poisson_1d/solution.pt"),
        device=device,
        dtype=torch.float64,
    ).requires_grad_(False)
    field = certify(
        model=model,
        grid=FourierGrid((2**25,), dtype=torch.float64),
        inputs=forcing_values,
        moment_order=16,
        derivatives=2,
        method=Method("ibp", "gaussian"),
    )

    dense_x = grid_nodes(DENSE)
    dense_u = sample_output(field.enclosure, dense_x)
    dense_exact = summarise_exact(exact_residual(dense_u, dense_x), dense_x)
    rule_i = {
        "grid": DENSE,
        "linf_inside_interval": dense_exact["inside_linf_interval"],
        "l2_within_upper": dense_exact["l2_within_upper"],
        "passed": dense_exact["inside_linf_interval"] and dense_exact["l2_within_upper"],
        "reference": dense_exact,
    }
    payload = {
        "stage": "interval_check",
        "anchor": "certificate computed with the authors' released code",
        "roundoff_enclosed": False,
        "rule_i": rule_i,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(json.dumps(rule_i, indent=2), flush=True)
    if not rule_i["passed"]:
        payload["stopped"] = (
            "Rule (i) failed. Later rules and the robustness tube were not run."
        )
        OUT_PATH.write_text(json.dumps(payload, indent=2))
        return 2

    usual_x = grid_nodes(USUAL)
    usual_u = sample_output(field.enclosure, usual_x)
    usual_exact_rho = exact_residual(usual_u, usual_x)
    dense_exact_rho = exact_residual(dense_u, dense_x)
    usual_exact = summarise_exact(usual_exact_rho, usual_x)

    auditor = MojuAudit()
    usual_audit = auditor.run(usual_x, usual_u, forcing_values(usual_x))
    dense_audit = auditor.run(dense_x, dense_u, forcing_values(dense_x))
    usual_gap = nodewise(usual_audit["residual"], usual_exact_rho)
    dense_gap = nodewise(dense_audit["residual"], dense_exact_rho)

    def with_gap(report: dict, gap: dict, count: int) -> dict:
        report = dict(report)
        report["nodewise_full"] = gap["full"]
        report["nodewise_interior"] = gap["interior"]
        report["nodewise_full_index"] = gap["full_index"]
        allowance = ALLOWANCE[count]
        report["nodewise_full_within_allowance"] = gap["full"] <= allowance["full"]
        report["nodewise_interior_within_allowance"] = (
            gap["interior"] <= allowance["interior"]
        )
        return report

    usual_report = with_gap(
        moju_against_certificate(usual_audit, USUAL), usual_gap, USUAL
    )
    dense_report = with_gap(
        moju_against_certificate(dense_audit, DENSE), dense_gap, DENSE
    )
    dense_moju_abs = dense_audit["residual"].abs()

    resolution_rows = []
    for count in RESOLUTIONS:
        if count == USUAL:
            resolution_rows.append(
                {
                    "grid": count,
                    "linf": usual_report["linf"],
                    "l2": usual_report["l2"],
                    "tier": usual_report["tier"],
                    "score": usual_report["score"],
                }
            )
            continue
        if count == DENSE:
            resolution_rows.append(
                {
                    "grid": count,
                    "linf": dense_report["linf"],
                    "l2": dense_report["l2"],
                    "tier": dense_report["tier"],
                    "score": dense_report["score"],
                }
            )
            continue
        nodes = grid_nodes(count)
        values = sample_output(field.enclosure, nodes)
        audited = auditor.run(nodes, values, forcing_values(nodes))
        resolution_rows.append(
            {
                "grid": count,
                "linf": audited["max_abs"],
                "l2": audited["l2"],
                "tier": audited["tier"],
                "score": audited["score"],
                "x_worst": audited["x_worst"],
            }
        )
    tiers = [row["tier"] for row in resolution_rows]
    stride = DENSE // 2048
    profile_x = dense_x[::stride]
    payload = {
        "stage": "comparison",
        "anchor": "certificate computed with the authors' released code",
        "roundoff_enclosed": False,
        "certified_interval": [LINF_LOWER, LINF_UPPER],
        "certified_l2_upper": L2_UPPER,
        "rule_i": rule_i,
        "exact": {"usual": usual_exact, "dense": dense_exact},
        "moju": {"usual": usual_report, "dense": dense_report},
        "rule_ii": {
            "usual_nodewise_met": (
                usual_report["nodewise_full_within_allowance"]
                and usual_report["nodewise_interior_within_allowance"]
            ),
            "dense_nodewise_met": (
                dense_report["nodewise_full_within_allowance"]
                and dense_report["nodewise_interior_within_allowance"]
            ),
            "usual_interval_distance_explained": usual_report[
                "interval_distance_within_allowance"
            ],
            "dense_interval_distance_explained": dense_report[
                "interval_distance_within_allowance"
            ],
        },
        "rule_iii": {
            "moju": coverage(usual_report, dense_report, usual_x),
            "exact": coverage(usual_exact, dense_exact, usual_x),
        },
        "rule_iv": {
            "resolutions": resolution_rows,
            "tiers": tiers,
            "stable": len(set(tiers)) == 1,
            "criterion": "overall_admissibility_level identical at N = 64, 256, 1024, 4096",
        },
        "profile": {
            "x": profile_x.tolist(),
            "exact_abs": dense_exact_rho.abs()[::stride].tolist(),
            "moju_abs": dense_moju_abs[::stride].tolist(),
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("rule_ii", "rule_iii", "rule_iv")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
