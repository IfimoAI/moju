"""
§1 acceptance: calibrated patch implied-identifiability (Moju 2.7.0 item 1).

Exact registration (matches docs/design/2.7.0-plan.md §1.6; do not retune after results):

Seed → family / noise colour / σ (× ‖field‖_rms)
-------------------------------------------------
| seed | family   | kind   | colour | σ_frac |
|------|----------|--------|--------|--------|
| 101  | advdiff  | clean  | —      | —      |
| 102  | advdiff  | noise  | white  | 1e-4   |
| 103  | advdiff  | noise  | white  | 1e-3   |
| 104  | advdiff  | noise  | pink   | 1e-4   |
| 105  | advdiff  | noise  | pink   | 1e-3   |
| 201  | fourier  | clean  | —      | —      |
| 202  | fourier  | noise  | white  | 1e-4   |
| 203  | fourier  | noise  | white  | 1e-3   |
| 204  | fourier  | noise  | pink   | 1e-4   |
| 205  | fourier  | noise  | pink   | 1e-3   |
| 301  | tg       | clean  | —      | —      |
| 302  | tg       | noise  | white  | 1e-4   |
| 303  | tg       | noise  | white  | 1e-3   |
| 304  | tg       | noise  | pink   | 1e-4   |
| 305  | tg       | noise  | pink   | 1e-3   |
| 701–708 | surrogate_trained (heat MLP) | — | — |
| 801–802 | held-out wave MLP (1I only) | — | — |

Calibration seeds (conformal s): 102,104 / 202,204 / 302,304 / 701,703,705,707.
Evaluation: all clean + remaining noisy/surrogate seeds. Held-out never in calibration.

Grids: f64 (Nx,Nt) ∈ {(64,32),(128,64),(256,64)}; f32 {(32,16),(64,32),(128,32)}.
TG uses square N∈{64,128,256} f64 and {32,64,128} f32 (nt unused).
Patch size: 1D=8, 2D=8×8. Noise estimator default: spectral_tail.
Surrogate checkpoints: tests/goldens/calibrated_patch/*.npz (SHA-256 below).

Legacy baseline: ResidualEngine(..., implied_identifiability="legacy") on the same
cell; term-fraction gate default 0.1 when the maker uses viscosity conditioning;
otherwise the engine's native finite implied mask. Never uses the true parameter
for the legacy gate.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from moju.monitor import ResidualEngine
from moju.monitor.analytic_flows import (
    advection_diffusion_1d,
    fourier_heat_1d,
    taylor_green_2d,
)
from moju.monitor.implied_calibrated_patch import (
    broadcast_patch_values,
    conformal_scale,
    coverage_pass_threshold,
    run_calibrated_patches,
)
from moju.monitor.path_b_derivatives import PathBGridConfig

# --- Exact seed registry (2.8.0 #74; dual sets) ---
PHASE = {
    0: ("white", 1e-4),
    1: ("white", 1e-3),
    2: ("pink", 1e-4),
    3: ("pink", 1e-3),
}

def _noise_meta(seed: int, base: int, family: str) -> Dict[str, Any]:
    if seed == base:
        return {"family": family, "kind": "clean"}
    color, sigma = PHASE[(seed - base) % 4]
    return {"family": family, "kind": "noise", "color": color, "sigma": sigma}

SEED_TABLE: Dict[int, Dict[str, Any]] = {}
for _s in range(2501, 2511):
    SEED_TABLE[_s] = _noise_meta(_s, 2501, "advdiff")
for _s in range(2521, 2531):
    SEED_TABLE[_s] = _noise_meta(_s, 2521, "fourier")
for _s in range(2541, 2551):
    SEED_TABLE[_s] = _noise_meta(_s, 2541, "tg")
for _s in range(2561, 2573):
    SEED_TABLE[_s] = {"family": "surrogate", "kind": "surrogate"}
for _s in (2581, 2582):
    SEED_TABLE[_s] = {"family": "heldout_wave", "kind": "heldout"}
# Confirmation set
for _s in range(2601, 2611):
    SEED_TABLE[_s] = _noise_meta(_s, 2601, "advdiff")
for _s in range(2621, 2631):
    SEED_TABLE[_s] = _noise_meta(_s, 2621, "fourier")
for _s in range(2641, 2651):
    SEED_TABLE[_s] = _noise_meta(_s, 2641, "tg")
for _s in range(2661, 2673):
    SEED_TABLE[_s] = {"family": "surrogate", "kind": "surrogate"}
for _s in (2681, 2682):
    SEED_TABLE[_s] = {"family": "heldout_wave", "kind": "heldout"}

def _cal_low_sigma(seeds, base):
    out = set()
    for s in seeds:
        if s == base:
            continue
        color, sigma = PHASE[(s - base) % 4]
        if sigma == 1e-4:
            out.add(s)
    return out

CAL_SEEDS = {
    "advdiff": _cal_low_sigma(range(2501, 2511), 2501) | _cal_low_sigma(range(2601, 2611), 2601),
    "fourier": _cal_low_sigma(range(2521, 2531), 2521) | _cal_low_sigma(range(2621, 2631), 2621),
    "tg": _cal_low_sigma(range(2541, 2551), 2541) | _cal_low_sigma(range(2641, 2651), 2641),
    "surrogate": set(range(2561, 2573, 2)) | set(range(2661, 2673, 2)),
}

PRIMARY = {
    "advdiff": list(range(2501, 2511)),
    "fourier": list(range(2521, 2531)),
    "tg": list(range(2541, 2551)),
    "surrogate": list(range(2561, 2573)),
    "heldout": [2581, 2582],
}
CONFIRMATION = {
    "advdiff": list(range(2601, 2611)),
    "fourier": list(range(2621, 2631)),
    "tg": list(range(2641, 2651)),
    "surrogate": list(range(2661, 2673)),
    "heldout": [2681, 2682],
}
ACTIVE_SET = "primary"  # flipped by eval script / parametrize
GRIDS_F64 = ((64, 32), (128, 64), (256, 64))
GRIDS_F32 = ((32, 16), (64, 32), (128, 32))
TG_N_F64 = (64, 128, 256)
TG_N_F32 = (32, 64, 128)

_GOLDEN_DIR = Path(__file__).resolve().parent / "goldens" / "calibrated_patch"
SURROGATE_CHECKPOINT_PATH = _GOLDEN_DIR / "surrogate_heat_mlp.npz"
WAVE_CHECKPOINT_PATH = _GOLDEN_DIR / "surrogate_wave_mlp.npz"
SURROGATE_CHECKPOINT_SHA256 = (
    "f623d5feacd7f35cb344585db66646af2fea11f943678526869c026fd9102157"
)
WAVE_CHECKPOINT_SHA256 = (
    "27cacc428132bd3aaeb8da98023e6794aafcf7638993d3dcf667d39dc045c1a7"
)


def _pink_like(white: np.ndarray) -> np.ndarray:
    pink = np.cumsum(white, axis=-1)
    s = float(np.std(pink)) or 1.0
    w = float(np.std(white)) or 1.0
    return pink * (w / s)


def _add_noise(field: np.ndarray, seed: int, sigma_frac: float, color: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.asarray(field, dtype=float)
    rms = float(np.sqrt(np.mean(arr**2))) or 1.0
    white = rng.normal(0.0, sigma_frac * rms, size=arr.shape)
    noise = white if color == "white" else _pink_like(white)
    return arr + noise


def _load_npz(path: Path, expected_sha: str) -> Tuple[Dict[str, np.ndarray], str]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == expected_sha, f"checkpoint hash mismatch for {path.name}: {digest}"
    z = np.load(path)
    return {k: z[k] for k in z.files}, digest


def _mlp_forward(x: np.ndarray, W1, b1, W2, b2) -> np.ndarray:
    return np.tanh(x @ W1 + b1) @ W2 + b2


@pytest.fixture(scope="module")
def heat_surrogate():
    return _load_npz(SURROGATE_CHECKPOINT_PATH, SURROGATE_CHECKPOINT_SHA256)


@pytest.fixture(scope="module")
def wave_surrogate():
    return _load_npz(WAVE_CHECKPOINT_PATH, WAVE_CHECKPOINT_SHA256)


def _mesh_1d(nx: int, nt: int, dtype=np.float64):
    x = np.linspace(0.0, 1.0, nx, dtype=dtype)
    t = np.linspace(0.0, 0.2, nt, dtype=dtype)
    T, X = np.meshgrid(t, x, indexing="ij")
    return x, t, X, T


def _legacy_from_engine(debug: Mapping_like) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pointwise_value, identifiable_mask) from engine closure_debug row."""
    # Prefer viscosity-conditioned fields
    for key in ("mu_tilde_pointwise", "nu_tilde_pointwise", "implied"):
        if key in debug and debug[key] is not None:
            vals = np.asarray(debug[key], dtype=float)
            break
    else:
        raise KeyError("no implied value field in closure_debug")
    if "identifiable_mask" in debug and debug["identifiable_mask"] is not None:
        mask = np.asarray(debug["identifiable_mask"], dtype=bool)
    else:
        mask = np.isfinite(vals)
    # Squeeze trailing singleton if present
    if vals.ndim == mask.ndim + 1 and vals.shape[-1] == 1:
        vals = vals[..., 0]
    return vals, mask


# typing alias without importing Mapping everywhere
Mapping_like = Dict[str, Any]


def _run_legacy_fourier(T, T_t, T_lap, *, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    ones = np.ones_like(T)
    state = {
        "T": jnp.asarray(T),
        "T_t": jnp.asarray(T_t),
        "T_laplacian": jnp.asarray(T_lap),
        "k": jnp.asarray(200.0 * ones),
        "rho": jnp.asarray(2700.0 * ones),
        "cp": jnp.asarray(900.0 * ones),
    }
    eng = ResidualEngine(
        laws=[{"name": "fourier_conduction"}],
        constants={"alpha": float(alpha), "fo": float(alpha), "L": 1.0, "t": 1.0},
        implied_identifiability="legacy",
        implied_error_estimates=False,
    )
    r = eng.compute_residuals(state, weighted_norms=False)
    dbg = (r.get("closure_debug") or {})["thermal_diffusivity/law_fourier_conduction"]
    return _legacy_from_engine(dbg)


def _run_legacy_advdiff(u, u_t, u_x, u_xx, *, kappa: float, c: float) -> Tuple[np.ndarray, np.ndarray]:
    # Map to phi_* convention used by advection_diffusion
    state = {
        "phi": jnp.asarray(u),
        "phi_t": jnp.asarray(u_t),
        "phi_grad": jnp.asarray(u_x)[..., None],
        "phi_laplacian": jnp.asarray(u_xx),
        "u": jnp.asarray(np.broadcast_to(c, np.asarray(u).shape))[..., None]
        if np.asarray(u).ndim >= 1
        else jnp.asarray([c]),
    }
    # pe = |u| L / kappa with |u|=c, L=1
    pe = abs(c) / kappa if kappa != 0 else 1.0
    eng = ResidualEngine(
        laws=[
            {
                "name": "advection_diffusion",
                "state_map": {
                    "phi_t": "phi_t",
                    "u": "u",
                    "phi_grad": "phi_grad",
                    "phi_laplacian": "phi_laplacian",
                    "pe": "pe",
                },
            }
        ],
        constants={"kappa": float(kappa), "pe": float(pe), "L": 1.0, "u_speed": float(c)},
        implied_identifiability="legacy",
        implied_error_estimates=False,
    )
    r = eng.compute_residuals(state, weighted_norms=False)
    cd = r.get("closure_debug") or {}
    key = next(iter(cd))
    return _legacy_from_engine(cd[key])


def _run_legacy_tg(fields, *, re: float) -> Tuple[np.ndarray, np.ndarray]:
    state = {
        "u": jnp.asarray(fields["u"]),
        "u_t": jnp.asarray(fields["u_t"]),
        "p": jnp.asarray(fields["p"]),
        "x": jnp.asarray(fields["x"]),
        "y": jnp.asarray(fields["y"]),
    }
    eng = ResidualEngine(
        laws=[{"name": "momentum_navier_stokes"}],
        constants={"rho": 1.0, "U": 1.0, "L": 1.0, "re": float(re), "mu": 1.0 / float(re)},
        implied_identifiability="legacy",
        implied_error_estimates=False,
    )
    n = int(np.asarray(fields["x"]).shape[0])
    grid = PathBGridConfig(spatial_dimension=2, fd_order=4, periodic=True)
    r = eng.compute_residuals(
        state, weighted_norms=False, auto_path_b_derivatives=grid, fill_law_fd=True
    )
    cd = r.get("closure_debug") or {}
    key = next(iter(cd))
    vals, mask = _legacy_from_engine(cd[key])
    return vals, mask


def _build_fourier_cell(nx, nt, seed: int, dtype=np.float64) -> Dict[str, Any]:
    meta = SEED_TABLE[seed]
    x, t, X, Tm = _mesh_1d(nx, nt, dtype)
    alpha = 0.01
    raw = fourier_heat_1d(jnp.asarray(X), jnp.asarray(Tm), alpha=alpha)
    T = np.asarray(raw["T"], dtype=float)
    Tt = np.asarray(raw["T_t"], dtype=float)
    Txx = np.asarray(raw["T_laplacian"], dtype=float)
    if meta["kind"] == "noise":
        T = _add_noise(T, seed, meta["sigma"], meta["color"])
        # Recompute derivatives from noisy field (realistic)
        ht = float(t[1] - t[0])
        hx = float(x[1] - x[0])
        Tt = np.gradient(T, ht, axis=0)
        Txx = np.gradient(np.gradient(T, hx, axis=1), hx, axis=1)
    leg_vals, leg_mask = _run_legacy_fourier(T, Tt, Txx, alpha=alpha)
    return {
        "num": Tt,
        "den": Txx,
        "field": T,
        "truth": alpha,
        "family": "fourier",
        "seed": seed,
        "nx": nx,
        "nt": nt,
        "dtype": dtype,
        "legacy_vals": leg_vals,
        "legacy_mask": leg_mask,
    }


def _build_advdiff_cell(nx, nt, seed: int, dtype=np.float64) -> Dict[str, Any]:
    meta = SEED_TABLE[seed]
    x, t, X, Tm = _mesh_1d(nx, nt, dtype)
    kappa, c = 0.01, 0.5
    raw = advection_diffusion_1d(jnp.asarray(X), jnp.asarray(Tm), kappa=kappa, c=c)
    u = np.asarray(raw["u"], dtype=float)
    ut = np.asarray(raw["u_t"], dtype=float)
    ux = np.asarray(raw["u_x"], dtype=float)
    uxx = np.asarray(raw["u_xx"], dtype=float)
    if meta["kind"] == "noise":
        u = _add_noise(u, seed, meta["sigma"], meta["color"])
        ht = float(t[1] - t[0])
        hx = float(x[1] - x[0])
        ut = np.gradient(u, ht, axis=0)
        ux = np.gradient(u, hx, axis=1)
        uxx = np.gradient(ux, hx, axis=1)
    num = ut + c * ux
    leg_vals, leg_mask = _run_legacy_advdiff(u, ut, ux, uxx, kappa=kappa, c=c)
    return {
        "num": num,
        "den": uxx,
        "field": u,
        "truth": kappa,
        "family": "advdiff",
        "seed": seed,
        "nx": nx,
        "nt": nt,
        "dtype": dtype,
        "legacy_vals": leg_vals,
        "legacy_mask": leg_mask,
    }


def _build_tg_cell(n: int, seed: int, dtype=np.float64) -> Dict[str, Any]:
    meta = SEED_TABLE[seed]
    re = 100.0
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=dtype)
    X, Y = np.meshgrid(x, x, indexing="ij")
    raw = taylor_green_2d(jnp.asarray(X), jnp.asarray(Y), jnp.asarray(0.05, dtype=dtype), re=re)
    fields = {
        "u": np.asarray(raw["u"], dtype=float),
        "u_t": np.asarray(raw["u_t"], dtype=float),
        "p": np.asarray(raw["p"], dtype=float),
        "x": x,
        "y": x,
    }
    if meta["kind"] == "noise":
        fields["u"] = _add_noise(fields["u"], seed, meta["sigma"], meta["color"])
    # num/den for calibrated patches: use projected momentum residual / laplacian (component 0)
    u_lap = np.asarray(raw["u_laplacian"], dtype=float)
    # After noise, FD laplacian from Path B is handled in legacy; for calibrated use analytic dens
    # Prefer residual RHS ~ mu * lap from clean structure; for noisy rebuild weakly
    mu = 1.0 / re
    den_clean = u_lap[..., 0] if u_lap.ndim == 3 else u_lap
    if meta["kind"] == "noise":
        # EIV twin: clean constitutive numerator, noisy FD regressor from the field
        hx = float(x[1] - x[0])
        u0 = fields["u"][..., 0]
        u0_xx = np.gradient(np.gradient(u0, hx, axis=0), hx, axis=0)
        u0_yy = np.gradient(np.gradient(u0, hx, axis=1), hx, axis=1)
        den = u0_xx + u0_yy
        num = mu * den_clean
    else:
        den = den_clean
        num = mu * den
    leg_vals, leg_mask = _run_legacy_tg(fields, re=re)
    num_2d = num
    den_2d = den
    return {
        "num": num_2d,
        "den": den_2d,
        "field": fields["u"][..., 0],
        "truth": mu,
        "family": "tg",
        "seed": seed,
        "nx": n,
        "nt": n,
        "dtype": dtype,
        "legacy_vals": leg_vals if leg_vals.ndim == 2 else np.asarray(leg_vals),
        "legacy_mask": leg_mask if leg_mask.ndim == 2 else np.asarray(leg_mask),
    }


def _build_surrogate_cell(weights, nx, nt, seed: int, dtype=np.float64) -> Dict[str, Any]:
    x, t, X, Tm = _mesh_1d(nx, nt, dtype)
    pts = np.stack([X.reshape(-1), Tm.reshape(-1)], axis=1)
    T = _mlp_forward(
        pts, weights["W1"], weights["b1"], weights["W2"], weights["b2"]
    ).reshape(X.shape)
    ht = float(t[1] - t[0])
    hx = float(x[1] - x[0])
    Tt = np.gradient(T, ht, axis=0)
    Txx = np.gradient(np.gradient(T, hx, axis=1), hx, axis=1)
    alpha = float(weights["alpha"][0])
    leg_vals, leg_mask = _run_legacy_fourier(T, Tt, Txx, alpha=alpha)
    return {
        "num": Tt,
        "den": Txx,
        "field": T,
        "truth": alpha,
        "family": "surrogate",
        "seed": seed,
        "nx": nx,
        "nt": nt,
        "dtype": dtype,
        "legacy_vals": leg_vals,
        "legacy_mask": leg_mask,
    }


def _eval_cell(cell: Dict[str, Any], s: float) -> Dict[str, Any]:
    truth = float(cell["truth"])
    res = run_calibrated_patches(
        numerator=cell["num"],
        denominator=cell["den"],
        field_for_noise=cell["field"],
        declared=truth,
        conformal_s=s,
    )
    cal_vals, cal_ret = broadcast_patch_values(res)
    leg_vals = np.asarray(cell["legacy_vals"], dtype=float)
    leg_mask = np.asarray(cell["legacy_mask"], dtype=bool)
    # Align shapes if needed
    if leg_vals.shape != cal_vals.shape and leg_vals.size == cal_vals.size:
        leg_vals = leg_vals.reshape(cal_vals.shape)
        leg_mask = leg_mask.reshape(cal_vals.shape)
    # Like-for-like domain: points covered by a complete calibrated patch
    covered = res.patch_index_map >= 0
    if covered.shape != cal_vals.shape and covered.size == cal_vals.size:
        covered = covered.reshape(cal_vals.shape)

    cov = None
    if res.n_retained > 0:
        ok = 0
        for i in range(res.n_patches):
            if not res.identifiable_mask[i]:
                continue
            lo = res.patch_value[i] - res.error_half_width[i]
            hi = res.patch_value[i] + res.error_half_width[i]
            if lo <= truth <= hi:
                ok += 1
        cov = ok / res.n_retained
    sharp = None
    if res.n_retained > 0:
        rel = [
            res.error_half_width[i] / max(abs(res.patch_value[i]), 1e-12)
            for i in range(res.n_patches)
            if res.identifiable_mask[i]
        ]
        sharp = float(np.median(rel))

    def _frac(mask, vals, domain):
        dom = np.asarray(domain, dtype=bool)
        n = int(dom.sum()) if dom.any() else int(mask.size)
        if n <= 0:
            return 0.0, float("nan"), 0.0, 0.0
        mask_d = np.asarray(mask, dtype=bool) & dom
        ident = float(mask_d.sum() / n)
        if mask_d.any():
            err = np.abs(vals[mask_d] - truth) / max(abs(truth), 1e-12)
            acc = float(np.median(err))
            unsafe = float((err > 0.10).sum() / n)
            safe_count = int((err <= 0.10).sum())
        else:
            acc = float("nan")
            unsafe = 0.0
            safe_count = 0
        safe_frac = float(safe_count / n)
        return ident, acc, unsafe, safe_frac

    c_ident, c_acc, c_unsafe, c_safe = _frac(cal_ret, cal_vals, covered)
    l_ident, l_acc, l_unsafe, l_safe = _frac(
        leg_mask & np.isfinite(leg_vals), leg_vals, covered
    )
    return {
        "coverage": cov,
        "sharpness": sharp,
        "n_retained_patches": int(res.n_retained),
        "cal_ident": c_ident,
        "leg_ident": l_ident,
        "cal_safe": c_safe,
        "leg_safe": l_safe,
        "cal_acc": c_acc,
        "leg_acc": l_acc,
        "cal_unsafe": c_unsafe,
        "leg_unsafe": l_unsafe,
        "n_leg_points": int(leg_mask.sum()),
        "dtype": cell["dtype"],
        "family": cell["family"],
        "nx": cell["nx"],
        "seed": cell["seed"],
        "conformal_scale": float(s),
    }


def _learn_s(cells: List[Dict[str, Any]]) -> float:
    if not cells:
        return 1.0
    truth = cells[0]["truth"]
    dtype = cells[0]["dtype"]
    nominal = 0.90 if dtype == np.float64 else 0.80
    vals, ys = [], []
    for cell in cells:
        res = run_calibrated_patches(
            numerator=cell["num"],
            denominator=cell["den"],
            field_for_noise=cell["field"],
            declared=truth,
            conformal_s=1.0,
        )
        for i in range(res.n_patches):
            if res.identifiable_mask[i] and math.isfinite(res.patch_value[i]):
                vals.append(res.patch_value[i])
                ys.append(res.error_half_width[i])
    s, _status = conformal_scale(vals, ys, truth, nominal=nominal)
    return float(s)


def _evaluation_suite(heat_surrogate, seed_set: str = "primary") -> List[Dict[str, Any]]:
    weights, _ = heat_surrogate
    table = PRIMARY if seed_set == "primary" else CONFIRMATION
    cells_cal: List[Dict[str, Any]] = []
    cells_eval: List[Dict[str, Any]] = []

    def _place(cell: Dict[str, Any]):
        fam = cell["family"]
        seed = cell["seed"]
        if seed in CAL_SEEDS.get(fam, set()):
            cells_cal.append(cell)
        else:
            cells_eval.append(cell)

    for dtype, grids in ((np.float64, GRIDS_F64), (np.float32, GRIDS_F32)):
        for nx, nt in grids:
            for seed in table["advdiff"]:
                _place(_build_advdiff_cell(nx, nt, seed, dtype))
            for seed in table["fourier"]:
                _place(_build_fourier_cell(nx, nt, seed, dtype))
        ns = TG_N_F64 if dtype == np.float64 else TG_N_F32
        for n in ns:
            for seed in table["tg"]:
                _place(_build_tg_cell(n, seed, dtype))

    for nx, nt in GRIDS_F64[:2]:
        for seed in table["surrogate"]:
            _place(_build_surrogate_cell(weights, nx, nt, seed, np.float64))

    # User-supplied exchangeable calibration → family s; else default s=1
    s_by_family = {
        fam: _learn_s([c for c in cells_cal if c["family"] == fam])
        for fam in ("advdiff", "fourier", "tg", "surrogate")
    }
    out = []
    for cell in cells_eval:
        s = s_by_family.get(cell["family"], 1.0)
        m = _eval_cell(cell, s)
        m["s_by_family"] = s_by_family
        m["seed_set"] = seed_set
        # Abstention / insufficient retention: score as zero retention + 1A fail marker
        if m["n_retained_patches"] < 50:
            m["coverage"] = 0.0
            m["cal_safe"] = 0.0
            m["abstained"] = True
        else:
            m["abstained"] = False
        out.append(m)
    return out


@pytest.fixture(scope="module")
def suite_primary(heat_surrogate):
    return _evaluation_suite(heat_surrogate, "primary")


@pytest.fixture(scope="module")
def suite_confirmation(heat_surrogate):
    return _evaluation_suite(heat_surrogate, "confirmation")


@pytest.fixture(scope="module")
def suite(suite_primary):
    return suite_primary


def test_1h_defaults_legacy_export():
    eng = ResidualEngine(laws=[{"name": "fourier_conduction"}], constants={"alpha": 0.01})
    assert getattr(eng, "implied_identifiability", "legacy") == "legacy"


def test_seed_table_matches_plan():
    assert SEED_TABLE[2501]["kind"] == "clean"
    assert SEED_TABLE[2505]["color"] == "white" and SEED_TABLE[2505]["sigma"] == 1e-4
    assert SEED_TABLE[2521]["kind"] == "clean"
    assert 2503 in CAL_SEEDS["advdiff"]
    assert PRIMARY["heldout"] == [2581, 2582]
    assert CONFIRMATION["advdiff"][0] == 2601


def _assert_1a_1b(suite):
    # Coverage estimated only for cells with ≥50 retained patches (same as 2.7.0).
    # Amendment E: skipped_insufficient_calibration / full abstention → zero retention
    # in 1D/1E (handled there); families that never reach n≥50 fail 1A here.
    fam_seen = {}
    for m in suite:
        n = m["n_retained_patches"]
        fam = m["family"]
        fam_seen.setdefault(fam, False)
        if n < 50:
            continue
        fam_seen[fam] = True
        p = 0.90 if m["dtype"] == np.float64 else 0.80
        thr = coverage_pass_threshold(p, n)
        assert m["coverage"] is not None
        assert m["coverage"] + 1e-12 >= thr, (
            f"coverage fail {m['family']} seed={m['seed']} nx={m['nx']}: "
            f"{m['coverage']:.3f} < {thr:.3f} (n={n})"
        )
    for fam, ok in fam_seen.items():
        assert ok, f"1A fail: family {fam} never retained ≥50 patches (abstention)"


def _assert_1c(suite):
    best = {}
    for m in suite:
        key = (m["family"], str(m["dtype"]))
        if key not in best or m["nx"] > best[key]["nx"]:
            best[key] = m
    for key, m in best.items():
        if m["n_retained_patches"] == 0 or m["sharpness"] is None:
            continue
        assert m["sharpness"] <= 10.0 + 1e-12, f"1C fail {key}: {m['sharpness']}"


def _assert_1d_1e_1f_1g(suite):
    finest_nx = {np.float64: 256, np.float32: 128}
    safes_cal, safes_leg = [], []
    for m in suite:
        n_patch = m["n_retained_patches"]
        n_leg = m["n_leg_points"]
        insufficient = n_patch < 50
        insufficient_both = insufficient and n_leg < 50
        if insufficient and not insufficient_both:
            # abstention → zero calibrated safe retention
            safes_cal.append(0.0)
            safes_leg.append(m["leg_safe"])
            continue
        if insufficient_both:
            continue
        if m["nx"] == finest_nx.get(m["dtype"], -1):
            assert m["cal_safe"] + 1e-12 >= m["leg_safe"], (
                f"1D fail {m['family']} seed={m['seed']}: "
                f"cal_safe={m['cal_safe']:.3f} leg_safe={m['leg_safe']:.3f}"
            )
            if math.isfinite(m["cal_acc"]) and math.isfinite(m["leg_acc"]):
                assert m["cal_acc"] <= m["leg_acc"] + 1e-9, (
                    f"1F fail {m['family']}: cal={m['cal_acc']:.3g} leg={m['leg_acc']:.3g}"
                )
            assert m["cal_unsafe"] <= max(m["leg_unsafe"], 0.005) + 1e-12, (
                f"1G fail {m['family']}: cal={m['cal_unsafe']:.4f} leg={m['leg_unsafe']:.4f}"
            )
        safes_cal.append(m["cal_safe"])
        safes_leg.append(m["leg_safe"])
    assert safes_cal and safes_leg
    assert float(np.mean(safes_cal)) + 1e-12 >= float(np.mean(safes_leg)) + 0.05, (
        f"1E fail: mean cal_safe={np.mean(safes_cal):.3f} leg_safe={np.mean(safes_leg):.3f}"
    )


def test_1a_1b_coverage(suite):
    _assert_1a_1b(suite)


def test_1c_sharpness_finest(suite):
    _assert_1c(suite)


def test_1d_1e_1f_1g_like_for_like(suite):
    _assert_1d_1e_1f_1g(suite)


def test_confirmation_1a_1h(suite_confirmation):
    _assert_1a_1b(suite_confirmation)
    _assert_1c(suite_confirmation)
    _assert_1d_1e_1f_1g(suite_confirmation)


def test_1i_heldout_wave_report_only(wave_surrogate):
    weights, digest = wave_surrogate
    assert digest == WAVE_CHECKPOINT_SHA256
    x, t, X, Tm = _mesh_1d(64, 32)
    pts = np.stack([X.reshape(-1), Tm.reshape(-1)], axis=1)
    u = _mlp_forward(
        pts, weights["W1"], weights["b1"], weights["W2"], weights["b2"]
    ).reshape(X.shape)
    ht = float(t[1] - t[0])
    hx = float(x[1] - x[0])
    ut = np.gradient(u, ht, axis=0)
    uxx = np.gradient(np.gradient(u, hx, axis=1), hx, axis=1)
    cell = {
        "num": ut,
        "den": uxx + 1e-3,
        "field": u,
        "truth": float(weights["c"][0]),
        "family": "heldout_wave",
        "dtype": np.float64,
        "nx": 64,
        "nt": 32,
        "seed": 2581,
        "legacy_vals": np.full_like(u, np.nan),
        "legacy_mask": np.zeros_like(u, dtype=bool),
    }
    # Report-only: do not assert thresholds
    metrics = _eval_cell(cell, 1.0)
    assert "coverage" in metrics
