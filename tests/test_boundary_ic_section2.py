"""
§2 acceptance: boundary- and initial-condition audit (Moju 2.8.0 / #75).

Registration: docs/design/2.8.0-plan.md §2, 2.8.0-registration-log.md.

Seeds 1801–1830. Phase (seed-1801)%4 → white/1e-4, white/1e-3, pink/1e-4, pink/1e-3.
Noise everywhere including faces and IC slice. ε_ref=1e-2.
Amplitudes {0.5,1,2,5,10}×ε_ref. Strict per-sign scoring for 2A/2B/2D.
≥150 clean units per twin for 2C.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor import (
    BoundarySpec,
    InitialConditionSpec,
    ResidualEngine,
    admissibility_level,
    audit,
)
from moju.monitor.auditor import ADM_HIGH_THRESHOLD, DEFAULT_NONDIM_R_NORM_SCALE_K
from moju.monitor.boundary_ic import (
    FAILURE_DIRICHLET,
    FAILURE_IC,
    FAILURE_NEUMANN,
    FAILURE_NOSLIP,
    FAILURE_PERIODIC,
)
from moju.monitor.fd_stencils import diff1_uniform

EPS_REF = float(DEFAULT_NONDIM_R_NORM_SCALE_K)  # 1e-2
AMPLITUDES = (0.5, 1.0, 2.0, 5.0, 10.0)
SEEDS = list(range(1801, 1831))
NX = 128
NT = 8
TAXONOMY = {
    FAILURE_DIRICHLET,
    FAILURE_NEUMANN,
    FAILURE_PERIODIC,
    FAILURE_NOSLIP,
    FAILURE_IC,
}

SEED_NOISE: Dict[int, Tuple[str, float]] = {}
for i, seed in enumerate(SEEDS):
    phase = i % 4
    if phase == 0:
        SEED_NOISE[seed] = ("white", 1e-4)
    elif phase == 1:
        SEED_NOISE[seed] = ("white", 1e-3)
    elif phase == 2:
        SEED_NOISE[seed] = ("pink", 1e-4)
    else:
        SEED_NOISE[seed] = ("pink", 1e-3)


def _x_grid(n: int = NX) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def _t_grid(n: int = NT) -> np.ndarray:
    return np.linspace(0.0, 0.1, n)


def _surrogate_noise(
    field: np.ndarray,
    seed: int,
    *,
    color: str | None = None,
    sigma_frac: float | None = None,
) -> np.ndarray:
    if color is None or sigma_frac is None:
        primary = int(seed)
        if primary not in SEED_NOISE:
            primary = 1801 + (abs(int(seed)) % 30)
        color, sigma_frac = SEED_NOISE[primary]
    rng = np.random.default_rng(int(seed))
    arr = np.asarray(field, dtype=float)
    rms = float(np.sqrt(np.mean(arr**2))) or 1.0
    white = rng.normal(0.0, float(sigma_frac) * rms, size=arr.shape)
    if color == "white":
        return white
    pink = np.cumsum(white, axis=-1)
    s = float(np.std(pink)) or 1.0
    w = float(np.std(white)) or 1.0
    return pink * (w / s)


def _fd_grad_x(u: np.ndarray, hx: float) -> np.ndarray:
    return np.asarray(diff1_uniform(jnp.asarray(u), float(hx), axis=-1, order=4))


def _dirichlet_field(twin: str = "analytic", seed: int = 1801) -> Dict[str, Any]:
    x = _x_grid()
    t = _t_grid()
    T, X = np.meshgrid(t, x, indexing="ij")
    u = np.sin(np.pi * X) * np.exp(-T)
    hx = float(x[1] - x[0])
    state: Dict[str, Any] = {
        "x": x,
        "t": t,
        "u_ic": np.sin(np.pi * x),
        "hx": hx,
    }
    if twin == "noisy":
        state["u"] = u + _surrogate_noise(u, seed)
    else:
        state["u"] = u
    if twin == "fd":
        state["u_x"] = _fd_grad_x(state["u"], hx)
    elif twin == "analytic":
        state["u_x"] = np.pi * np.cos(np.pi * X) * np.exp(-T)
    elif twin == "noisy":
        state["u_x"] = _fd_grad_x(state["u"], hx)
    return state


def _neumann_field(twin: str = "analytic", seed: int = 1801) -> Dict[str, Any]:
    x = _x_grid()
    t = _t_grid()
    T, X = np.meshgrid(t, x, indexing="ij")
    u = np.cos(np.pi * X) * np.ones_like(T)
    ux_exact = -np.pi * np.sin(np.pi * X) * np.ones_like(T)
    hx = float(x[1] - x[0])
    state: Dict[str, Any] = {"x": x, "t": t, "hx": hx}
    if twin == "noisy":
        state["u"] = u + _surrogate_noise(u, seed)
        state["u_x"] = ux_exact + _surrogate_noise(ux_exact, seed + 10_000)
    elif twin == "fd":
        state["u"] = u
        state["u_x"] = _fd_grad_x(u, hx)
    else:
        state["u"] = u
        state["u_x"] = ux_exact
    return state


def _periodic_field(twin: str = "analytic", seed: int = 1801) -> Dict[str, Any]:
    x = _x_grid()
    t = _t_grid()
    T, X = np.meshgrid(t, x, indexing="ij")
    u = np.sin(2.0 * np.pi * X) * np.exp(-0.5 * T)
    u = u.copy()
    u[..., -1] = u[..., 0]
    state: Dict[str, Any] = {"x": x, "t": t, "hx": float(x[1] - x[0])}
    if twin == "noisy":
        state["u"] = u + _surrogate_noise(u, seed)
    else:
        state["u"] = u
    if twin in ("fd", "noisy"):
        state["u_x"] = _fd_grad_x(state["u"], state["hx"])
    return state


def _noslip_field(twin: str = "analytic", seed: int = 1801) -> Dict[str, Any]:
    return _dirichlet_field(twin=twin, seed=seed)


def _inject_dirichlet(state: Dict[str, Any], segment: str, amp: float) -> Dict[str, Any]:
    out = dict(state)
    u = np.array(out["u"], copy=True)
    if segment in ("left", "x0", "west"):
        u[..., 0] = u[..., 0] + amp
    else:
        u[..., -1] = u[..., -1] + amp
    out["u"] = u
    return out


def _inject_neumann(state: Dict[str, Any], segment: str, amp: float) -> Dict[str, Any]:
    out = dict(state)
    ux = np.array(out["u_x"], copy=True)
    if segment in ("left", "x0", "west"):
        ux[..., 0] = ux[..., 0] - amp
    else:
        ux[..., -1] = ux[..., -1] + amp
    out["u_x"] = ux
    return out


def _inject_periodic(state: Dict[str, Any], amp: float) -> Dict[str, Any]:
    out = dict(state)
    u = np.array(out["u"], copy=True)
    u[..., 0] = u[..., 0] + amp
    out["u"] = u
    return out


def _inject_ic(state: Dict[str, Any], amp: float) -> Dict[str, Any]:
    out = dict(state)
    u = np.array(out["u"], copy=True)
    u[0, ...] = u[0, ...] + amp
    out["u"] = u
    return out


def _engine(**extra: Any) -> ResidualEngine:
    hx = float(_x_grid()[1] - _x_grid()[0])
    return ResidualEngine(laws=[], constants={"hx": hx}, **extra)


def _audit_bc(
    state: Dict[str, Any],
    boundary_specs: Sequence[Any],
    ic_specs: Sequence[Any] | None = None,
) -> Dict[str, Any]:
    eng = _engine(
        boundary_specs=list(boundary_specs),
        initial_condition_specs=list(ic_specs or []),
    )
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    return audit(eng.log, last_residual_dict=residuals)


def _bc_keys(report: Mapping[str, Any]) -> List[str]:
    return [
        k
        for k in (report.get("per_key") or {})
        if k.startswith("boundary_conditions/") or k.startswith("initial_conditions/")
    ]


def _is_flagged(row: Mapping[str, Any]) -> bool:
    level = row.get("admissibility_level")
    if level is not None and level != "High Admissibility":
        return True
    score = row.get("admissibility_score")
    if score is None:
        return False
    try:
        return float(score) < float(ADM_HIGH_THRESHOLD)
    except (TypeError, ValueError):
        return True


def _sample_flag_rate(report: Mapping[str, Any]) -> Tuple[float, int, int]:
    keys = _bc_keys(report)
    if not keys:
        return 0.0, 0, 0
    flagged = sum(1 for k in keys if _is_flagged(report["per_key"][k]))
    return flagged / len(keys), flagged, len(keys)


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    phat = (k + 1.0) / (n + 2.0)
    z = 1.6448536269514722
    se = (phat * (1.0 - phat) / n) ** 0.5
    return float(min(1.0, phat + z * se))


def _kind_of_key(key: str) -> str:
    if key.startswith("initial_conditions/"):
        return "ic"
    if key.endswith("/dirichlet"):
        return "dirichlet"
    if key.endswith("/neumann"):
        return "neumann"
    if "periodic" in key:
        return "periodic"
    if key.endswith("/noslip"):
        return "noslip"
    return "other"


def test_seed_noise_table_registered():
    assert SEED_NOISE[1801] == ("white", 1e-4)
    assert SEED_NOISE[1804] == ("pink", 1e-3)
    assert SEEDS[0] == 1801 and SEEDS[-1] == 1830
    assert len(SEED_NOISE) == 30


def test_2e_defaults_no_bc_ic_categories():
    state = _dirichlet_field("analytic", 1801)
    eng = _engine()
    residuals = eng.compute_residuals(state, run_mode="eval", weighted_norms=False)
    report = audit(eng.log, last_residual_dict=residuals)
    assert "boundary_conditions" not in (report.get("per_category") or {})
    assert "initial_conditions" not in (report.get("per_category") or {})
    assert report.get("violation_locations") in (None, [])


@pytest.mark.parametrize("twin", ["analytic", "fd", "noisy"])
def test_2c_false_alarm_rate(twin: str):
    flagged_units = 0
    total_units = 0
    by_kind: Dict[str, List[bool]] = {}
    for seed in SEEDS:
        st = _dirichlet_field(twin, seed)
        report = _audit_bc(
            st,
            [
                BoundarySpec("dirichlet", "left", 0.0, state_key="u"),
                BoundarySpec("dirichlet", "right", 0.0, state_key="u"),
            ],
            [InitialConditionSpec("u", st["u_ic"], t0=0.0)],
        )
        for k in _bc_keys(report):
            hit = _is_flagged(report["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(_kind_of_key(k), []).append(hit)

        st_n = _neumann_field(twin, seed)
        report_n = _audit_bc(
            st_n,
            [
                BoundarySpec("neumann", "left", 0.0, state_key="u"),
                BoundarySpec("neumann", "right", 0.0, state_key="u"),
            ],
        )
        for k in _bc_keys(report_n):
            hit = _is_flagged(report_n["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(_kind_of_key(k), []).append(hit)

        st_p = _periodic_field(twin, seed)
        report_p = _audit_bc(st_p, [BoundarySpec("periodic", "left", 0.0, state_key="u")])
        for k in _bc_keys(report_p):
            hit = _is_flagged(report_p["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(_kind_of_key(k), []).append(hit)

        st_s = _noslip_field(twin, seed)
        report_s = _audit_bc(st_s, [BoundarySpec("noslip", "left", 0.0, state_key="u")])
        for k in _bc_keys(report_s):
            hit = _is_flagged(report_s["per_key"][k])
            flagged_units += int(hit)
            total_units += 1
            by_kind.setdefault(_kind_of_key(k), []).append(hit)

    assert total_units >= 150, f"2C sample size twin={twin}: n={total_units}"
    far = flagged_units / total_units
    ucb = _clopper_pearson_upper(flagged_units, total_units)
    kind_report = {
        k: {
            "far": float(np.mean(v)),
            "n": len(v),
            "flagged": int(np.sum(v)),
            "ucb95": _clopper_pearson_upper(int(np.sum(v)), len(v)),
        }
        for k, v in by_kind.items()
    }
    assert far <= 0.02, (
        f"2C fail twin={twin}: FAR={far:.4f} UCB95={ucb:.4f} n={total_units} "
        f"by_kind={kind_report}"
    )


def _detection_suite(twin: str) -> Dict[str, Any]:
    """Strict scoring: each signed injection is a separate trial."""
    det_ge3: List[bool] = []
    det_1x: List[bool] = []
    loc_ok: List[bool] = []
    taxonomy_ok: List[bool] = []

    for seed in SEEDS:
        for amp_mult in AMPLITUDES:
            amp = amp_mult * EPS_REF
            for sgn in (-1.0, 1.0):
                signed = float(sgn) * amp

                st = _inject_dirichlet(_dirichlet_field(twin, seed), "left", signed)
                report = _audit_bc(
                    st,
                    [
                        BoundarySpec("dirichlet", "left", 0.0, state_key="u"),
                        BoundarySpec("dirichlet", "right", 0.0, state_key="u"),
                    ],
                )
                left_key = "boundary_conditions/left/dirichlet"
                flagged = _is_flagged(report["per_key"][left_key])
                if amp_mult >= 3.0:
                    det_ge3.append(flagged)
                    locs = report.get("violation_locations") or []
                    loc_ok.append(
                        any(
                            loc.get("segment") == "left"
                            and loc.get("failure_type") == FAILURE_DIRICHLET
                            for loc in locs
                        )
                        if flagged
                        else False
                    )
                    taxonomy_ok.extend(loc.get("failure_type") in TAXONOMY for loc in locs)
                if abs(amp_mult - 1.0) < 1e-12:
                    det_1x.append(flagged)

                st_n = _inject_neumann(_neumann_field(twin, seed), "right", signed)
                report_n = _audit_bc(
                    st_n,
                    [
                        BoundarySpec("neumann", "left", 0.0, state_key="u"),
                        BoundarySpec("neumann", "right", 0.0, state_key="u"),
                    ],
                )
                right_key = "boundary_conditions/right/neumann"
                flagged_n = _is_flagged(report_n["per_key"][right_key])
                if amp_mult >= 3.0:
                    det_ge3.append(flagged_n)
                    locs = report_n.get("violation_locations") or []
                    loc_ok.append(
                        any(
                            loc.get("segment") == "right"
                            and loc.get("failure_type") == FAILURE_NEUMANN
                            for loc in locs
                        )
                        if flagged_n
                        else False
                    )
                    taxonomy_ok.extend(loc.get("failure_type") in TAXONOMY for loc in locs)
                if abs(amp_mult - 1.0) < 1e-12:
                    det_1x.append(flagged_n)

                st_p = _inject_periodic(_periodic_field(twin, seed), signed)
                report_p = _audit_bc(
                    st_p, [BoundarySpec("periodic", "left", 0.0, state_key="u")]
                )
                pkeys = [k for k in report_p["per_key"] if k.startswith("boundary_conditions/")]
                flagged_p = any(_is_flagged(report_p["per_key"][k]) for k in pkeys)
                if amp_mult >= 3.0:
                    det_ge3.append(flagged_p)
                    locs = report_p.get("violation_locations") or []
                    loc_ok.append(
                        any(loc.get("failure_type") == FAILURE_PERIODIC for loc in locs)
                        if flagged_p
                        else False
                    )
                    taxonomy_ok.extend(loc.get("failure_type") in TAXONOMY for loc in locs)
                if abs(amp_mult - 1.0) < 1e-12:
                    det_1x.append(flagged_p)

                base_i = _dirichlet_field(twin, seed)
                st_i = _inject_ic(base_i, signed)
                report_i = _audit_bc(
                    st_i,
                    [BoundarySpec("dirichlet", "left", 0.0, state_key="u")],
                    [InitialConditionSpec("u", base_i["u_ic"], t0=0.0)],
                )
                ik = "initial_conditions/u"
                flagged_i = _is_flagged(report_i["per_key"][ik])
                if amp_mult >= 3.0:
                    det_ge3.append(flagged_i)
                    locs = report_i.get("violation_locations") or []
                    loc_ok.append(
                        any(loc.get("failure_type") == FAILURE_IC for loc in locs)
                        if flagged_i
                        else False
                    )
                    taxonomy_ok.extend(loc.get("failure_type") in TAXONOMY for loc in locs)
                if abs(amp_mult - 1.0) < 1e-12:
                    det_1x.append(flagged_i)

                st_s = _inject_dirichlet(_noslip_field(twin, seed), "left", signed)
                report_s = _audit_bc(st_s, [BoundarySpec("noslip", "left", 0.0, state_key="u")])
                sk = "boundary_conditions/left/noslip"
                flagged_s = _is_flagged(report_s["per_key"][sk])
                if amp_mult >= 3.0:
                    det_ge3.append(flagged_s)
                    locs = report_s.get("violation_locations") or []
                    loc_ok.append(
                        any(
                            loc.get("failure_type") == FAILURE_NOSLIP
                            and loc.get("segment") == "left"
                            for loc in locs
                        )
                        if flagged_s
                        else False
                    )
                    taxonomy_ok.extend(loc.get("failure_type") in TAXONOMY for loc in locs)
                if abs(amp_mult - 1.0) < 1e-12:
                    det_1x.append(flagged_s)

    return {
        "det_ge3": float(np.mean(det_ge3)) if det_ge3 else 0.0,
        "det_1x": float(np.mean(det_1x)) if det_1x else 0.0,
        "loc": float(np.mean(loc_ok)) if loc_ok else 0.0,
        "tax": float(np.mean(taxonomy_ok)) if taxonomy_ok else 0.0,
        "n_ge3": len(det_ge3),
        "n_1x": len(det_1x),
    }


@pytest.mark.parametrize("twin", ["analytic", "fd", "noisy"])
def test_2a_2b_2d_2f_detection_localisation_taxonomy(twin: str):
    stats = _detection_suite(twin)
    assert stats["n_ge3"] > 0 and stats["n_1x"] > 0
    assert stats["det_ge3"] >= 0.95, f"2A fail twin={twin}: {stats['det_ge3']:.3f} (strict)"
    assert stats["det_1x"] >= 0.80, f"2B fail twin={twin}: {stats['det_1x']:.3f} (strict)"
    assert stats["loc"] >= 0.90, f"2D fail twin={twin}: {stats['loc']:.3f} (strict)"
    assert stats["tax"] >= 1.0 - 1e-12, f"2F fail twin={twin}: {stats['tax']:.3f}"


def test_opt_in_affects_overall_when_bc_flagged():
    st = _inject_dirichlet(_dirichlet_field("analytic", 1801), "left", 10.0 * EPS_REF)
    report = _audit_bc(
        st,
        [
            BoundarySpec("dirichlet", "left", 0.0, state_key="u"),
            BoundarySpec("dirichlet", "right", 0.0, state_key="u"),
        ],
    )
    assert "boundary_conditions" in report["per_category"]
    assert report["overall_admissibility_level"] != "High Admissibility"
    assert admissibility_level(report["per_category"]["boundary_conditions"]) != "High Admissibility"


def test_2g_floor_fields_present():
    st = _dirichlet_field("noisy", 1801)
    report = _audit_bc(
        st,
        [BoundarySpec("dirichlet", "left", 0.0, state_key="u")],
    )
    locs = report.get("violation_locations") or []
    assert locs
    for k in ("floor_noise", "error_floor", "ev_correction", "n_samples", "noise_method"):
        assert k in locs[0]
