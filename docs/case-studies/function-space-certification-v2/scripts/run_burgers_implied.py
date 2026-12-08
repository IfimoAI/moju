#!/usr/bin/env python3
"""Burgers implied-ν headline: Moju vs certified intervals (after PLAN + allowances)."""

from __future__ import annotations

import json
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch

jax.config.update("jax_enable_x64", True)

from common import (
    BURGERS_FIELD_RESOLUTION,
    BURGERS_LENGTHS,
    BURGERS_MOJU_GRIDS,
    BURGERS_SHA,
    BURGERS_TIME_HORIZON,
    BURGERS_VISCOSITY,
    CERT_ROOT,
    RESULTS,
    burgers_initial,
    require_sha,
    write_json_allowing_null,
)

from lean_no.certify import certify
from lean_no.domain import FourierGrid
from lean_no.methods import Method
from lean_no.models import restore_fno
from moju.monitor.auditor import ResidualEngine, audit
from moju.monitor.path_b_derivatives import PathBGridConfig


ORDERS = ((0, 0), (1, 0), (0, 1), (2, 0))


def build_field():
    path = CERT_ROOT / "models/burgers_1d/solution.pt"
    require_sha(path, BURGERS_SHA)
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = restore_fno(checkpoint, device=torch.device("cpu"), dtype=torch.float64)
    return certify(
        model=model,
        grid=FourierGrid(BURGERS_FIELD_RESOLUTION, BURGERS_LENGTHS, torch.float64),
        inputs=burgers_initial,
        moment_order=16,
        moment_batch=65536,
        chunk_size=65536,
        derivatives=2,
        method=Method("ibp", "gaussian", strategy="taylor_cell"),
    )


def sample_enclosures(field, x: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Pointwise certified intervals on mesh with leading time: shapes (nt, nx)."""
    tt, xx = np.meshgrid(t, x, indexing="ij")  # (nt, nx)
    centers = torch.tensor(
        np.stack(
            [xx.reshape(-1) / BURGERS_LENGTHS[0], tt.reshape(-1) / BURGERS_LENGTHS[1]],
            axis=1,
        ),
        dtype=torch.float64,
    )
    batch = 2048
    lowers = {order: [] for order in ORDERS}
    uppers = {order: [] for order in ORDERS}
    for start in range(0, centers.shape[0], batch):
        chunk = centers[start : start + batch]
        jets = field.enclosure.enclose(chunk, torch.zeros_like(chunk), orders=ORDERS)
        for order, form in zip(ORDERS, jets):
            interval = form.actual
            lowers[order].append(interval.lower.detach().cpu().numpy().reshape(-1))
            uppers[order].append(interval.upper.detach().cpu().numpy().reshape(-1))
    shape = tt.shape
    out = {}
    names = {(0, 0): "u", (1, 0): "u_x", (0, 1): "u_t", (2, 0): "u_xx"}
    for order, name in names.items():
        lo = np.concatenate(lowers[order]).reshape(shape)
        hi = np.concatenate(uppers[order]).reshape(shape)
        out[f"{name}_lower"] = lo
        out[f"{name}_upper"] = hi
        out[f"{name}_mid"] = 0.5 * (lo + hi)
    return out


def interval_mul(a_lo, a_hi, b_lo, b_hi):
    corners = np.stack([a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi], axis=0)
    return corners.min(axis=0), corners.max(axis=0)


def interval_add(a_lo, a_hi, b_lo, b_hi):
    return a_lo + b_lo, a_hi + b_hi


def interval_div(n_lo, n_hi, d_lo, d_hi):
    contains_zero = (d_lo <= 0.0) & (d_hi >= 0.0)
    rec_lo = np.where(d_hi < 0.0, 1.0 / d_hi, np.where(d_lo > 0.0, 1.0 / d_hi, np.nan))
    rec_hi = np.where(d_hi < 0.0, 1.0 / d_lo, np.where(d_lo > 0.0, 1.0 / d_lo, np.nan))
    swap = rec_lo > rec_hi
    rec_lo, rec_hi = np.where(swap, rec_hi, rec_lo), np.where(swap, rec_lo, rec_hi)
    q_lo, q_hi = interval_mul(n_lo, n_hi, rec_lo, rec_hi)
    q_lo = np.where(contains_zero, np.nan, q_lo)
    q_hi = np.where(contains_zero, np.nan, q_hi)
    return q_lo, q_hi, contains_zero


def certified_nu(enclosures: dict[str, np.ndarray]):
    ux_u_lo, ux_u_hi = interval_mul(
        enclosures["u_lower"],
        enclosures["u_upper"],
        enclosures["u_x_lower"],
        enclosures["u_x_upper"],
    )
    n_lo, n_hi = interval_add(
        enclosures["u_t_lower"],
        enclosures["u_t_upper"],
        ux_u_lo,
        ux_u_hi,
    )
    return interval_div(
        n_lo,
        n_hi,
        enclosures["u_xx_lower"],
        enclosures["u_xx_upper"],
    )


def moju_implied(
    x: np.ndarray,
    t: np.ndarray,
    u_mid: np.ndarray,
    *,
    boundary_closure: str = "matching",
) -> dict[str, Any]:
    # u_mid is (nt, nx); Moju Burgers wants trailing component axis.
    u = jnp.asarray(u_mid[..., None])
    engine = ResidualEngine(
        constants={"U": 1.0, "L": 1.0, "re": 100.0},
        laws=[{"name": "burgers_equation"}],
        law_implied_audits=True,
    )
    grid = PathBGridConfig(
        layout="separable",
        spatial_dimension=1,
        steady=False,
        key_x="x",
        key_t="t",
        diff_method="fd",
        fd_order=4,
        fd_order_time=4,
        boundary_closure=boundary_closure,
        periodic=True,
    )
    state = {"x": jnp.asarray(x), "t": jnp.asarray(t), "u": u}
    residuals = engine.compute_residuals(
        state,
        auto_path_b_derivatives=grid,
        fill_law_fd=True,
        weighted_norms=False,
        log_to_python=True,
    )
    basename = "kinematic_viscosity_from_re/law_burgers_equation"
    debug = (residuals.get("closure_debug") or {}).get(basename)
    if debug is None:
        raise RuntimeError(
            f"missing closure_debug entry; keys={list((residuals.get('closure_debug') or {}).keys())}"
        )
    implied = np.asarray(debug["implied"])
    mask = np.asarray(debug["identifiable_mask"], dtype=bool)
    report = audit(engine.log, last_residual_dict=residuals)
    return {
        "basename": basename,
        "nu_moju": implied,
        "identifiable_mask": mask,
        "meta": {
            "identifiable": bool(debug.get("identifiable")),
            "n_identifiable": int(debug.get("n_identifiable")),
            "n_total": int(debug.get("n_total")),
            "excluded_fraction": float(debug.get("excluded_fraction")),
            "conditioning_threshold": float(debug.get("conditioning_threshold")),
            "fit_quality_threshold": float(debug.get("fit_quality_threshold")),
            "min_identifiable_fraction": float(debug.get("min_identifiable_fraction")),
            "min_identifiable_count": int(debug.get("min_identifiable_count")),
            "status": debug.get("status"),
        },
        "audit": {
            "overall_admissibility_level": report.get("overall_admissibility_level"),
            "overall_admissibility_score": report.get("overall_admissibility_score"),
        },
        "boundary_closure": boundary_closure,
    }


def grid_nodes(nx: int, nt: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(nx, dtype=np.float64) / nx
    if nt == 17:
        t = np.arange(nt, dtype=np.float64) / 16.0
    else:
        t = np.linspace(0.0, BURGERS_TIME_HORIZON, nt, dtype=np.float64)
    t = np.clip(t, 0.0, BURGERS_LENGTHS[1] * (1.0 - 1e-12))
    return x, t


def _maybe_subsample(arr: np.ndarray, max_side: int = 128):
    a = np.asarray(arr)
    if a.ndim != 2:
        return a.tolist()
    nt, nx = a.shape
    st = max(1, math.ceil(nt / max_side))
    sx = max(1, math.ceil(nx / max_side))
    return a[::st, ::sx].tolist()


def evaluate_grid(field, nx: int, nt: int, allowances: dict | None) -> dict:
    x, t = grid_nodes(nx, nt)
    enc = sample_enclosures(field, x, t)
    nu_lo, nu_hi, unbounded = certified_nu(enc)
    primary = moju_implied(x, t, enc["u_mid"], boundary_closure="matching")
    identifiable = primary["identifiable_mask"]
    nu_m = primary["nu_moju"]
    finite_cert = ~unbounded & np.isfinite(nu_lo) & np.isfinite(nu_hi)
    # Optional pointwise allowance from frozen file.
    allow = 0.0
    allow_uncontrolled = False
    if allowances is not None:
        key = f"{nx}x{nt}"
        raw = (allowances.get("nu_allowance") or {}).get(key, 0.0)
        if raw is None:
            allow_uncontrolled = True
            allow = 0.0
        else:
            allow = float(raw)
    if allow_uncontrolled:
        inside = np.zeros_like(identifiable, dtype=bool)
    else:
        inside = (
            identifiable
            & finite_cert
            & (nu_m >= nu_lo - allow)
            & (nu_m <= nu_hi + allow)
        )
    below = np.where(identifiable & finite_cert & (nu_m < nu_lo), nu_lo - nu_m, 0.0)
    above = np.where(identifiable & finite_cert & (nu_m > nu_hi), nu_m - nu_hi, 0.0)
    excess = np.maximum(below, above)
    n_ident = int(identifiable.sum())
    n_inside = int(inside.sum())
    false_ident = identifiable & unbounded
    over_cautious = (~identifiable) & (~unbounded) & np.isfinite(nu_lo) & np.isfinite(nu_hi)
    delta = 0.01
    band_lo, band_hi = BURGERS_VISCOSITY - delta, BURGERS_VISCOSITY + delta
    cert_hits_band = finite_cert & (nu_hi >= band_lo) & (nu_lo <= band_hi)
    cert_excludes = finite_cert & ((nu_hi < band_lo) | (nu_lo > band_hi))
    moju_rel = np.abs(nu_m - BURGERS_VISCOSITY) / (abs(BURGERS_VISCOSITY) + 1e-30)
    return {
        "nx": nx,
        "nt": nt,
        "n_points": int(nx * nt),
        "allowance": None if allow_uncontrolled else allow,
        "allowance_uncontrolled": allow_uncontrolled,
        "n_identifiable": n_ident,
        "fraction_contained": None if n_ident == 0 else n_inside / n_ident,
        "worst_excess": None
        if n_ident == 0
        else float(np.max(excess[identifiable])),
        "n_false_identifiable": int(false_ident.sum()),
        "n_over_cautious": int(over_cautious.sum()),
        "n_unbounded_cert": int(unbounded.sum()),
        "n_cert_hits_declared_band": int((identifiable & cert_hits_band).sum()),
        "n_cert_excludes_declared": int((identifiable & cert_excludes).sum()),
        "moju_rel_dev_median_identifiable": None
        if n_ident == 0
        else float(np.nanmedian(moju_rel[identifiable])),
        "meta": primary["meta"],
        "audit": primary["audit"],
        "boundary_closure": primary["boundary_closure"],
        "x": x.tolist(),
        "t": t.tolist(),
        "nu_moju": _maybe_subsample(nu_m),
        "nu_cert_lower": _maybe_subsample(nu_lo),
        "nu_cert_upper": _maybe_subsample(nu_hi),
        "unbounded": _maybe_subsample(unbounded.astype(np.uint8)),
        "identifiable_mask": _maybe_subsample(identifiable.astype(np.uint8)),
        "u_mid": _maybe_subsample(enc["u_mid"]),
    }


def main() -> None:
    allowances = None
    path = RESULTS / "allowances.json"
    if path.exists():
        allowances = json.loads(path.read_text())
    print("building Burgers derivative field", BURGERS_FIELD_RESOLUTION, flush=True)
    field = build_field()
    grids = []
    for nx, nt in BURGERS_MOJU_GRIDS:
        print(f"grid {nx}x{nt}", flush=True)
        grids.append(evaluate_grid(field, nx, nt, allowances))
        write_json_allowing_null(
            RESULTS / "burgers_implied.json",
            {
                "stage": "burgers_implied_viscosity",
                "checkpoint_sha256": BURGERS_SHA,
                "declared_viscosity": BURGERS_VISCOSITY,
                "field_resolution": list(BURGERS_FIELD_RESOLUTION),
                "grids": grids,
            },
        )
    print(f"wrote {RESULTS / 'burgers_implied.json'}", flush=True)


if __name__ == "__main__":
    main()
