#!/usr/bin/env python3
"""Robustness-tube check from the registered plan.

Deviation, forced by this machine and fixed before the sample loop:
one continuum certification of an exact input at quadrature 2^20 took
162 seconds. Repeating that for 322 inputs would take about 14 hours.
Each tube input is evaluated with the same certify() call at quadrature
2^16, which took about 8 seconds on a0. On a0 the value-enclosure width
at 2^16 is about 1.0e-4, and the midpoint moved by at most 2.85e-6
between 2^16 and 2^18. The IBP width for this checkpoint is about
5.4e-3. A checked node violates when the enclosure midpoint lies
outside the intersection of the two cell bounds that meet at that node.
"""

from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

CERT_ROOT = Path(
    "/Users/abiodunolaoye/Documents/Projects/AI/Physics AI/function-space-certification-no"
)
CASE_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = CASE_DIR / "results" / "registered_comparison.json"
sys.path.insert(0, str(CERT_ROOT))

from lean_no.certify import certify  # noqa: E402
from lean_no.domain import FourierGrid  # noqa: E402
from lean_no.inputs import InputSet  # noqa: E402
from lean_no.methods import Method  # noqa: E402
from lean_no.models import load_fno  # noqa: E402
from scripts._shared.attacks import sample_ball, sparse_samples  # noqa: E402
from scripts._shared.inputs import (  # noqa: E402
    WitnessSearch,
    basis_values,
    center_values,
    input_limits,
    witness_input,
)

CASE = WitnessSearch(length=1.0, eps=0.001, full_resolution=2**20, grid_resolution=64)
POINT_QUADRATURE = 2**16
CHECK = 1024
BOUND_Q = 2**20
WORKERS = 4
SEARCH_STEPS = 20
SEARCH_STEP = 0.05
CHECKPOINT = CERT_ROOT / "models/poisson_1d/robustness.pt"


def project_l1(vector: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    flat = vector.detach().reshape(-1)
    if float(flat.abs().sum()) <= radius:
        return flat
    magnitude = flat.abs()
    ordered, _ = torch.sort(magnitude, descending=True)
    cumulative = torch.cumsum(ordered, 0) - radius
    index = torch.arange(1, flat.numel() + 1, dtype=flat.dtype)
    positive = ordered - cumulative / index > 0
    last = int(torch.nonzero(positive, as_tuple=False)[-1])
    theta = cumulative[last] / (last + 1)
    return torch.sign(flat) * torch.clamp(magnitude - theta, min=0)


def check_nodes() -> torch.Tensor:
    return torch.arange(CHECK, dtype=torch.float64) / CHECK


def adjacent_bounds(lower: torch.Tensor, upper: torch.Tensor, x: torch.Tensor):
    """Intersection of the two cells that meet at each check node."""
    index = torch.floor(x * BOUND_Q + 1e-9).to(torch.long) % BOUND_Q
    left = (index - 1) % BOUND_Q
    bound_lower = torch.maximum(lower[left], lower[index])
    bound_upper = torch.minimum(upper[left], upper[index])
    return bound_lower, bound_upper


def violation_amount(mid: torch.Tensor, bound_lower: torch.Tensor, bound_upper: torch.Tensor) -> torch.Tensor:
    return torch.maximum(mid - bound_upper, bound_lower - mid)


def evaluate_coefficients(coeffs) -> dict:
    torch.set_num_threads(2)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.path.insert(0, str(CERT_ROOT))
    from lean_no.certify import certify as certify_fn
    from lean_no.domain import FourierGrid as Grid
    from lean_no.methods import Method as MethodCls
    from lean_no.models import load_fno as load
    from scripts._shared.inputs import WitnessSearch as Search
    from scripts._shared.inputs import witness_input as make_input

    case = Search(length=1.0, eps=0.001, full_resolution=2**20, grid_resolution=64)
    model = load(str(CHECKPOINT), device=torch.device("cpu"), dtype=torch.float64).requires_grad_(False)
    function = make_input(case, torch.tensor(coeffs, dtype=torch.float64))
    field = certify_fn(
        model,
        Grid((POINT_QUADRATURE,), dtype=torch.float64),
        function,
        method=MethodCls("ibp", "gaussian"),
        derivatives=0,
    )
    x = torch.arange(CHECK, dtype=torch.float64) / CHECK
    forms = field.enclosure.enclose(x[:, None], torch.zeros_like(x[:, None]), values_only=True)
    form = forms[0]
    interval = form.actual if hasattr(form, "actual") else form
    lower = interval.lower.detach().real.reshape(-1)
    upper = interval.upper.detach().real.reshape(-1)
    return {
        "mid": ((lower + upper) / 2).tolist(),
        "width": float((upper - lower).abs().max().item()),
    }


def load_bounds():
    def forcing(x):
        return torch.sin(2 * math.pi * x) + 0.5 * torch.cos(4 * math.pi * x)

    model = load_fno(str(CHECKPOINT), device=torch.device("cpu"), dtype=torch.float64).requires_grad_(False)
    lipschitz, curvature = input_limits(CASE)
    certificate = certify(
        model,
        FourierGrid((BOUND_Q,), dtype=torch.float64),
        InputSet(forcing, epsilon=CASE.eps, lipschitz=lipschitz, curvature=curvature),
        chunk_size=64,
        method=Method("ibp", "gaussian"),
    )
    lower, upper = certificate.enclosure.cell_bounds
    return (
        lower.detach().real.reshape(-1).cpu(),
        upper.detach().real.reshape(-1).cpu(),
        float(certificate.cell_range_width.amax().item()),
        bool(certificate.roundoff_enclosed),
    )


def moju_tiers(samples: list[dict], finals: list[dict]) -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from moju.monitor import ResidualEngine, audit
    from moju.monitor.path_b_derivatives import PathBGridConfig

    engine = ResidualEngine(
        constants={"epsilon": 1.0},
        laws=[{"name": "poisson_equation"}],
        law_implied_audits=True,
    )
    config = PathBGridConfig(
        spatial_dimension=1,
        fd_order=4,
        periodic=False,
        diff_method="fd",
        boundary_closure="matching",
    )
    nodes = torch.arange(64, dtype=torch.float64) / 64
    center = center_values(CASE, nodes)
    basis = basis_values(CASE, nodes)

    def one(coeffs: torch.Tensor, midpoint: torch.Tensor) -> str:
        source = center + coeffs @ basis
        state = {
            "x": jnp.asarray(nodes),
            "phi": jnp.asarray(midpoint),
            "source": jnp.asarray(source),
        }
        engine._log.clear()
        engine._index = 0
        engine.compute_residuals(
            state,
            run_mode="training",
            auto_path_b_derivatives=config,
            fill_law_fd=True,
        )
        report = audit(engine.log)
        return str(report["overall_admissibility_level"])

    tiers = []
    for sample in samples:
        midpoint = torch.tensor(sample["mid"], dtype=torch.float64)[:: (CHECK // 64)]
        tiers.append(one(sample["coefficients"], midpoint))
    for final in finals:
        midpoint = torch.tensor(final["mid"], dtype=torch.float64)[:: (CHECK // 64)]
        tiers.append(one(final["coefficients"], midpoint))
    return {
        "count": len(tiers),
        "tiers": sorted(set(tiers)),
        "stable": len(set(tiers)) == 1,
        "level": tiers[0] if len(set(tiers)) == 1 else None,
    }


def main() -> int:
    torch.manual_seed(0)
    reference = torch.zeros(33, dtype=torch.float64)
    extremes = sparse_samples(33, reference)
    generator = torch.Generator().manual_seed(0)
    random_draws = sample_ball(256, 33, reference, generator)
    coefficients = torch.cat((extremes, random_draws), 0)
    if coefficients.shape != (322, 33):
        raise RuntimeError(f"expected 322 by 33 coefficients, got {tuple(coefficients.shape)}")

    print("computing IBP cell bounds", flush=True)
    lower, upper, width, roundoff = load_bounds()
    nodes = check_nodes()
    bound_lower, bound_upper = adjacent_bounds(lower, upper, nodes)
    print("ibp width", width, "roundoff_enclosed", roundoff, flush=True)

    rows = coefficients.tolist()
    print(f"evaluating {len(rows)} inputs at quadrature {POINT_QUADRATURE}", flush=True)
    evaluated = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for done, row in enumerate(pool.map(evaluate_coefficients, rows, chunksize=1), start=1):
            evaluated.append(row)
            if done % 16 == 0 or done == len(rows):
                print(f"evaluated {done} / {len(rows)}", flush=True)

    worst = -math.inf
    worst_index = 0
    violations = []
    samples = []
    for index, (coeffs, row) in enumerate(zip(coefficients, evaluated)):
        mid = torch.tensor(row["mid"], dtype=torch.float64)
        amount = violation_amount(mid, bound_lower, bound_upper)
        peak = float(amount.max().item())
        samples.append(
            {
                "coefficients": coeffs,
                "mid": row["mid"],
                "width": row["width"],
                "max_violation": peak,
            }
        )
        if peak > worst:
            worst = peak
            worst_index = index
        if peak > 0:
            violations.append({"index": index, "max_violation": peak, "kind": "sample"})

    tube = {
        "checkpoint_sha256": "b581d53f6a798f892922a33963f565bcb262de53f4118536b0ae8378e79fe654",
        "epsilon": 0.001,
        "bound": "function-space IBP cell bounds from the authors' certify()",
        "ibp_width_upper": width,
        "roundoff_enclosed": roundoff,
        "crown": "not run",
        "point_quadrature": POINT_QUADRATURE,
        "point_quadrature_reason": (
            "One exact-input certification at 2^20 took 162 s on this CPU. "
            "Point values use quadrature 2^16. On a0 the enclosure width there "
            "is about 1.0e-4, and midpoints moved by at most 2.85e-6 from 2^16 to 2^18."
        ),
        "sample_count": 322,
        "random_seed": 0,
        "adversarial_budget": {"starts": 2, "steps": SEARCH_STEPS, "step_size": SEARCH_STEP},
        "closest_violation": worst,
        "violations": violations,
    }
    payload = json.loads(OUT_PATH.read_text())
    payload["tube"] = tube
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print("closest violation", worst, "at", worst_index, "count", len(violations), flush=True)
    if violations:
        payload["tube"]["stopped"] = "A sampled output lies outside the IBP cell bounds."
        OUT_PATH.write_text(json.dumps(payload, indent=2))
        return 2

    # Second start: the random draw closest to a bound. Draws occupy rows 66:322.
    random_samples = samples[66:]
    second = max(range(len(random_samples)), key=lambda i: random_samples[i]["max_violation"])
    starts = [torch.zeros(33, dtype=torch.float64), random_samples[second]["coefficients"]]
    model = load_fno(str(CHECKPOINT), device=torch.device("cpu"), dtype=torch.float64)
    finals = []
    searches = []
    nodes64 = torch.arange(64, dtype=torch.float64) / 64
    center = center_values(CASE, nodes64)
    basis = basis_values(CASE, nodes64)
    step_lower = bound_lower[:: (CHECK // 64)]
    step_upper = bound_upper[:: (CHECK // 64)]
    for start in starts:
        accepted = []
        discrete_trace = []
        violated = False
        coefficients_step = start.detach()
        last_mid = None
        for _ in range(SEARCH_STEPS):
            coefficients_step = coefficients_step.detach().requires_grad_(True)
            forcing = center + coefficients_step @ basis
            prediction = model(forcing.reshape(1, 1, -1)).reshape(-1)
            objective = violation_amount(prediction, step_lower, step_upper).max()
            discrete_trace.append(float(objective.detach().item()))
            gradient = torch.autograd.grad(objective, coefficients_step)[0]
            coefficients_step = project_l1(
                coefficients_step.detach() + SEARCH_STEP * gradient.detach()
            )
            checked = evaluate_coefficients(coefficients_step.tolist())
            mid = torch.tensor(checked["mid"], dtype=torch.float64)
            last_mid = checked["mid"]
            peak = float(violation_amount(mid, bound_lower, bound_upper).max().item())
            accepted.append(peak)
            print("adversarial continuum peak", peak, flush=True)
            if peak > 0:
                violated = True
                violations.append({"max_violation": peak, "kind": "adversarial"})
                break
        finals.append({"coefficients": coefficients_step.detach(), "mid": last_mid})
        searches.append(
            {
                "discrete_objectives": discrete_trace,
                "continuum_peaks": accepted,
                "violated": violated,
            }
        )
        if violated:
            break

    tube["searches"] = searches
    tube["violations"] = violations
    payload["tube"] = tube
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    if violations:
        payload["tube"]["stopped"] = "An adversarial state lies outside the IBP cell bounds."
        OUT_PATH.write_text(json.dumps(payload, indent=2))
        return 2

    print("auditing Moju tiers", flush=True)
    tube["moju"] = moju_tiers(samples, finals)
    payload["tube"] = {
        key: value
        for key, value in tube.items()
    }
    # Drop per-sample midpoints before the final write; they are large and
    # the conclusions keep the violation peaks only.
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(json.dumps(tube["moju"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
