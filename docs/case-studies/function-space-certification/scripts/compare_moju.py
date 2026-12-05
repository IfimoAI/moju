#!/usr/bin/env python3
"""Pre-registered comparison of a Moju audit with the 1D Poisson residual certificate.

The protocol is docs/case-studies/function-space-certification/PLAN.md.
This script does not change those rules. It records one implementation
deviation: Moju fills a missing law Laplacian only when ``fill_law_fd=True``,
so the finite-difference rows pass that flag together with the grid config
named in the plan.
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
OUT_DIR = Path(__file__).resolve().parents[1] / "results"
SUMMARY = CERT_ROOT / "results" / "poisson_1d_residual" / "summary.json"

sys.path.insert(0, str(CERT_ROOT))

from lean_no.certify import certify  # noqa: E402
from lean_no.domain import FourierGrid  # noqa: E402
from lean_no.methods import Method  # noqa: E402
from lean_no.models import load_fno  # noqa: E402
from scripts._shared.attacks import sample_ball, sparse_samples  # noqa: E402
from scripts._shared.inputs import (  # noqa: E402
    WitnessSearch,
    basis_values,
    center_values,
)

SLACK = 1e-8
NATIVE = 64
DENSE = 4096
RESOLUTIONS = (32, 64, 128, 256)
SEARCH_NODES = 256
SEARCH_STEPS = 40
SEARCH_STEP = 0.05
RANDOM_COUNT = 4030  # 66 extremes + 4030 = the paper's 4096 witness budget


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


def layer_sample(enclosure, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Continuum value and second derivative, as enclosure midpoints."""
    centers = x.reshape(-1, 1).to(dtype=torch.float64)
    widths = torch.zeros_like(centers)
    value = midpoint(enclosure.enclose(centers, widths, values_only=True)[0])
    second = midpoint(enclosure.enclose(centers, widths, orders=((2,),))[0])
    width = 0.0
    return value, second, width


def rectangle_l2(residual: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(residual.square())).item())


def project_l1(vector: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    flat = vector.detach().reshape(-1)
    if float(flat.abs().sum()) <= radius:
        return flat
    magnitude = flat.abs()
    ordered, _ = torch.sort(magnitude, descending=True)
    cumulative = torch.cumsum(ordered, 0) - radius
    index = torch.arange(1, flat.numel() + 1, device=flat.device, dtype=flat.dtype)
    positive = ordered - cumulative / index > 0
    last = int(torch.nonzero(positive, as_tuple=False)[-1])
    theta = cumulative[last] / (last + 1)
    return torch.sign(flat) * torch.clamp(magnitude - theta, min=0)


def fornberg_weights(offsets: list[int], derivative: int = 2) -> list[float]:
    """Weights for the ``derivative`` at offset 0, using integer offsets."""
    count = len(offsets)
    weights = [[0.0] * (derivative + 1) for _ in range(count)]
    weights[0][0] = 1.0
    c1 = 1.0
    c4 = float(offsets[0])
    for i in range(1, count):
        degree = min(i, derivative)
        c2 = 1.0
        c5 = c4
        c4 = float(offsets[i])
        for j in range(i):
            c3 = float(offsets[i] - offsets[j])
            c2 *= c3
            if j == i - 1:
                for k in range(degree, 0, -1):
                    weights[i][k] = (
                        c1 * (k * weights[i - 1][k - 1] - c5 * weights[i - 1][k]) / c2
                    )
                weights[i][0] = -c1 * c5 * weights[i - 1][0] / c2
            for k in range(degree, 0, -1):
                weights[j][k] = (c4 * weights[j][k] - k * weights[j][k - 1]) / c3
            weights[j][0] = c4 * weights[j][0] / c3
        c1 = c2
    return [weights[j][derivative] for j in range(count)]


def torch_second_derivative(values: torch.Tensor, spacing: float) -> torch.Tensor:
    """Order-4 second derivative. Interior stencil plus 6-point one-sided ends.

    Used only as the adversarial-search objective, not as a reported residual.
    ``values`` has shape (batch, nodes).
    """
    nodes = values.shape[-1]
    output = torch.zeros_like(values)
    output[..., 2:-2] = (
        -values[..., :-4]
        + 16 * values[..., 1:-3]
        - 30 * values[..., 2:-2]
        + 16 * values[..., 3:-1]
        - values[..., 4:]
    ) / (12 * spacing * spacing)
    for index, side in ((0, range(0, 6)), (1, range(0, 6)), (nodes - 2, range(nodes - 6, nodes)), (nodes - 1, range(nodes - 6, nodes))):
        offsets = [point - index for point in side]
        weights = fornberg_weights(offsets, 2)
        acc = 0
        for point, weight in zip(side, weights):
            acc = acc + weight * values[..., point]
        output[..., index] = acc / (spacing * spacing)
    return output


def reproduction_numbers(summary: dict) -> dict:
    lower, upper = summary["residual_linf_interval"]
    return {
        "linf_lower": float(lower),
        "linf_upper": float(upper),
        "linf_width": float(upper) - float(lower),
        "l2_upper": float(summary["residual_l2_upper"]),
        "l2_lower": (
            None
            if summary.get("residual_l2_lower") is None
            else float(summary["residual_l2_lower"])
        ),
    }


def gate_text(numbers: dict) -> dict:
    checks = {
        "linf_upper": format(numbers["linf_upper"], ".3e"),
        "linf_width": format(numbers["linf_width"], ".3e"),
        "l2_upper": format(numbers["l2_upper"], ".3e"),
    }
    required = {
        "linf_upper": "1.105e-01",
        "linf_width": "1.061e-05",
        "l2_upper": "5.515e-02",
    }
    if numbers["l2_lower"] is not None:
        checks["l2_width"] = format(numbers["l2_upper"] - numbers["l2_lower"], ".3e")
        required["l2_width"] = "1.451e-05"
    return {
        "pass": all(checks[key] == required[key] for key in required),
        "checks": checks,
        "required": required,
    }


class MojuAudit:
    """One Poisson engine. Each call scores a single state."""

    def __init__(self) -> None:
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

    def run(self, x, phi, source, laplacian=None) -> dict:
        jnp = self.jnp
        state = {
            "x": jnp.asarray(x, dtype=jnp.float64),
            "phi": jnp.asarray(phi, dtype=jnp.float64),
            "source": jnp.asarray(source, dtype=jnp.float64),
        }
        kwargs = {}
        if laplacian is None:
            kwargs = {
                "auto_path_b_derivatives": self.fd_config,
                "fill_law_fd": True,
            }
        else:
            state["phi_laplacian"] = jnp.asarray(laplacian, dtype=jnp.float64)
        self.engine._log.clear()
        self.engine._index = 0
        residuals = self.engine.compute_residuals(state, run_mode="training", **kwargs)
        report = self.audit(self.engine.log)
        rho = torch.tensor(residuals["laws"]["poisson_equation"], dtype=torch.float64).reshape(-1)
        key = report["per_key"]["laws/poisson_equation"]
        worst = int(torch.argmax(rho.abs()).item())
        return {
            "residual": rho,
            "max_abs": float(rho.abs().max().item()),
            "l2": rectangle_l2(rho),
            "x_worst": float(x[worst]),
            "index_worst": worst,
            "tier": report["overall_admissibility_level"],
            "score": report["overall_admissibility_score"],
            "scale_k": key.get("scale_k"),
            "rms": key.get("rms"),
        }


def row_from_audit(name: str, kind: str, audit: dict, bounds: dict, x: torch.Tensor) -> dict:
    return {
        "row": name,
        "derivative": kind,
        "grid": int(x.numel()),
        "certified_linf_upper": bounds["linf_upper"],
        "certified_l2_upper": bounds["l2_upper"],
        "worst_abs": audit["max_abs"],
        "l2": audit["l2"],
        "tightness_linf": bounds["linf_upper"] / audit["max_abs"] if audit["max_abs"] else None,
        "tightness_l2": bounds["l2_upper"] / audit["l2"] if audit["l2"] else None,
        "tier": audit["tier"],
        "score": audit["score"],
        "scale_k": audit["scale_k"],
        "rms": audit["rms"],
        "x_worst": audit["x_worst"],
        "sound": (
            audit["max_abs"] <= bounds["linf_upper"] + SLACK
            and audit["l2"] <= bounds["l2_upper"] + SLACK
        ),
    }


def coverage(native: dict, dense: dict, native_x: torch.Tensor) -> dict:
    distance = float(torch.min(torch.abs(native_x - dense["x_worst"])).item())
    return {
        "native_over_dense_max": (
            None if dense["worst_abs"] == 0 else native["worst_abs"] / dense["worst_abs"]
        ),
        "dense_x_worst": dense["x_worst"],
        "distance_to_nearest_native_node": distance,
        "native_x_worst": native["x_worst"],
    }


def fno_on(model, values: torch.Tensor) -> torch.Tensor:
    output = model(values.reshape(1, 1, -1))
    return output.reshape(-1)


def summarise_probe(name: str, audits: list[dict]) -> dict:
    worst = max(audits, key=lambda item: item["max_abs"])
    return {
        "name": name,
        "count": len(audits),
        "worst_abs": worst["max_abs"],
        "worst_l2": worst["l2"],
        "worst_tier": worst["tier"],
        "worst_x": worst["x_worst"],
        "worst_coefficients": worst.get("coefficients"),
        "tiers": sorted({item["tier"] for item in audits}),
    }


def main() -> int:
    if not SUMMARY.is_file():
        print(json.dumps({"error": "reproduction summary missing", "path": str(SUMMARY)}))
        return 2
    summary = json.loads(SUMMARY.read_text())
    published = reproduction_numbers(summary)
    official = gate_text(published)
    if not official["pass"]:
        payload = {"stage": "reproduction_gate", "official": official, "published": published}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "comparison.json").write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return 2

    device = torch.device("cpu")
    model = load_fno(
        "models/poisson_1d/solution.pt", device=device, dtype=torch.float64
    ).requires_grad_(False)

    def forcing(x):
        return forcing_values(x)

    # Same certify() call as scripts/poisson_1d_residual.py. The published
    # norm comes from that script's residual_bound pass; point values are the
    # midpoints of this field, which is the object certify() returns.
    field = certify(
        model=model,
        grid=FourierGrid((2**25,), dtype=torch.float64),
        inputs=forcing,
        moment_order=16,
        derivatives=2,
        method=Method("ibp", "gaussian"),
    )

    auditor = MojuAudit()
    rows = []
    profiles = {}
    native_x = grid_nodes(NATIVE)
    dense_x = grid_nodes(DENSE)
    for name, x in (("native", native_x), ("dense", dense_x)):
        value, second, _ = layer_sample(field.enclosure, x)
        source = forcing_values(x)
        layer = auditor.run(x.numpy(), value.numpy(), source.numpy(), laplacian=second.numpy())
        finite = auditor.run(x.numpy(), value.numpy(), source.numpy(), laplacian=None)
        manual = (second + source).reshape(-1)
        wiring = float((layer["residual"] - manual).abs().max().item())
        if wiring > 1e-8:
            payload = {"stage": "moju_wiring", "row": name, "max_abs_difference": wiring}
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "comparison.json").write_text(json.dumps(payload, indent=2))
            print(json.dumps(payload, indent=2))
            return 5
        rows.append(row_from_audit(f"centre_{name}_layer", "layer_midpoint", layer, published, x))
        rows.append(row_from_audit(f"centre_{name}_fd", "moju_fd4", finite, published, x))
        profiles[name] = {
            "x": x.tolist(),
            "abs_layer": layer["residual"].abs().tolist(),
            "abs_fd": finite["residual"].abs().tolist(),
        }

    sound_rows = [row for row in rows if row["derivative"] == "layer_midpoint"]
    sound_ok = all(row["sound"] for row in sound_rows)
    layer_native = next(row for row in rows if row["row"] == "centre_native_layer")
    layer_dense = next(row for row in rows if row["row"] == "centre_dense_layer")
    fd_native = next(row for row in rows if row["row"] == "centre_native_fd")
    fd_dense = next(row for row in rows if row["row"] == "centre_dense_fd")
    result = {
        "reproduction": {"official": official, "numbers": published},
        "deviation": (
            "Finite-difference rows set fill_law_fd=True. Moju does not fill a "
            "law Laplacian from auto_path_b_derivatives alone. The grid config, "
            "order, periodicity, and scoring are the ones named in PLAN.md."
        ),
        "rows": rows,
        "coverage": {
            "layer": coverage(layer_native, layer_dense, native_x),
            "fd": coverage(fd_native, fd_dense, native_x),
        },
        "soundness_pass": sound_ok,
        "profiles": profiles,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not sound_ok:
        result["stopped"] = "soundness"
        (OUT_DIR / "comparison.json").write_text(json.dumps(result))
        print(json.dumps({"soundness_pass": False, "rows": rows}, indent=2))
        return 3

    resolution = []
    for count in RESOLUTIONS:
        nodes = grid_nodes(count)
        prediction = fno_on(model, forcing_values(nodes))
        audited = auditor.run(nodes.numpy(), prediction.detach().numpy(), forcing_values(nodes).numpy())
        resolution.append(
            {
                "grid": count,
                "worst_abs": audited["max_abs"],
                "l2": audited["l2"],
                "tier": audited["tier"],
                "score": audited["score"],
                "x_worst": audited["x_worst"],
                "scale_k": audited["scale_k"],
            }
        )
    tiers = [item["tier"] for item in resolution]
    result["resolution"] = resolution
    result["resolution_stable"] = len(set(tiers)) == 1
    result["verdict_tracks_residual"] = _tracks(resolution)

    case = WitnessSearch(length=1.0, eps=0.001, full_resolution=2**20, grid_resolution=NATIVE)
    reference = next(model.parameters())
    generator = torch.Generator(device="cpu").manual_seed(0)
    coefficients = torch.cat(
        (
            sparse_samples(33, reference),
            sample_ball(RANDOM_COUNT, 33, reference, generator),
        )
    )
    probe = {
        "native": _probe_grid(auditor, model, case, coefficients, NATIVE),
        "dense": _probe_grid(auditor, model, case, coefficients, DENSE),
    }
    result["probe_summary"] = {
        "native": summarise_probe("native", probe["native"]),
        "dense": summarise_probe("dense", probe["dense"]),
        "note": (
            "These inputs lie in the paper's Fourier witness family inside the "
            "robustness tube. Table 2 does not certify their residuals. They are "
            "not a soundness test."
        ),
    }
    start_zero = torch.zeros(33, dtype=torch.float64)
    worst_probe = max(probe["native"], key=lambda item: item["max_abs"])
    start_worst = torch.tensor(worst_probe["coefficients"], dtype=torch.float64)
    searched = []
    for label, start in (("zero", start_zero), ("worst_native_probe", start_worst)):
        end, objective = _ascend(model, case, start)
        searched.append({"start": label, "objective_l2": objective, "coefficients": end.tolist()})
    winner = max(searched, key=lambda item: item["objective_l2"])
    winner_c = torch.tensor(winner["coefficients"], dtype=torch.float64)
    winner_audits = {
        "native": _audit_coefficient(auditor, model, case, winner_c, NATIVE),
        "dense": _audit_coefficient(auditor, model, case, winner_c, DENSE),
    }
    for item in winner_audits.values():
        item.pop("residual", None)
    result["adversarial"] = {
        "budget": {
            "starts": 2,
            "steps": SEARCH_STEPS,
            "step_size": SEARCH_STEP,
            "nodes": SEARCH_NODES,
        },
        "trajectories": [
            {
                "start": item["start"],
                "objective_l2": item["objective_l2"],
                "coefficients_l1": float(sum(abs(value) for value in item["coefficients"])),
            }
            for item in searched
        ],
        "winner_start": winner["start"],
        "winner_moju": winner_audits,
    }
    # Profiles are large; keep them, the plot script needs them. Drop probe residuals.
    (OUT_DIR / "comparison.json").write_text(json.dumps(result))
    print(
        json.dumps(
            {
                "soundness_pass": True,
                "resolution_stable": result["resolution_stable"],
                "tiers": tiers,
                "rows": [
                    {key: row[key] for key in ("row", "worst_abs", "tightness_linf", "tier", "x_worst")}
                    for row in rows
                ],
            },
            indent=2,
        )
    )
    return 0


def _tracks(resolution: list[dict]) -> bool:
    rank = {
        "High Admissibility": 0,
        "Moderate Admissibility": 1,
        "Low Admissibility": 2,
        "Non-Admissible": 3,
    }
    for left in resolution:
        for right in resolution:
            if rank[left["tier"]] < rank[right["tier"]] and left["worst_abs"] > right["worst_abs"]:
                return False
    return True


def _probe_grid(auditor, model, case, coefficients: torch.Tensor, count: int) -> list[dict]:
    nodes = grid_nodes(count)
    center = center_values(case, nodes)
    basis = basis_values(case, nodes)
    rows = []
    for start in range(0, coefficients.shape[0], 64):
        block = coefficients[start : start + 64]
        forcing = center[None] + block @ basis
        prediction = model(forcing.unsqueeze(1)).detach().reshape(block.shape[0], count)
        for local, coeff in enumerate(block):
            audited = auditor.run(
                nodes.numpy(),
                prediction[local].numpy(),
                forcing[local].numpy(),
            )
            audited.pop("residual")
            audited["coefficients"] = coeff.tolist()
            rows.append(audited)
        print(f"probe grid {count}: {start + block.shape[0]} / {coefficients.shape[0]}", flush=True)
    return rows


def _audit_coefficient(auditor, model, case, coefficients: torch.Tensor, count: int) -> dict:
    nodes = grid_nodes(count)
    forcing = center_values(case, nodes) + coefficients @ basis_values(case, nodes)
    prediction = fno_on(model, forcing)
    audited = auditor.run(nodes.numpy(), prediction.detach().numpy(), forcing.numpy())
    audited["coefficients_l1"] = float(coefficients.abs().sum().item())
    return audited


def _ascend(model, case, start: torch.Tensor) -> tuple[torch.Tensor, float]:
    nodes = grid_nodes(SEARCH_NODES)
    center = center_values(case, nodes)
    basis = basis_values(case, nodes)
    spacing = 1.0 / SEARCH_NODES
    coefficients = start.detach().to(dtype=torch.float64)
    objective = 0.0
    for _ in range(SEARCH_STEPS):
        coefficients = coefficients.detach().requires_grad_(True)
        forcing = center + coefficients @ basis
        prediction = model(forcing.reshape(1, 1, -1)).reshape(-1)
        residual = torch_second_derivative(prediction[None], spacing)[0] + forcing
        objective_tensor = torch.sqrt(torch.mean(residual.square()))
        gradient = torch.autograd.grad(objective_tensor, coefficients)[0]
        coefficients = project_l1(coefficients.detach() + SEARCH_STEP * gradient.detach())
        objective = float(objective_tensor.detach().item())
    coefficients = coefficients.detach()
    with torch.no_grad():
        forcing = center + coefficients @ basis
        prediction = model(forcing.reshape(1, 1, -1)).reshape(-1)
        residual = torch_second_derivative(prediction[None], spacing)[0] + forcing
        objective = float(torch.sqrt(torch.mean(residual.square())).item())
    return coefficients, objective


if __name__ == "__main__":
    sys.exit(main())
