"""
Opt-in force–field consistency on exact body surfaces (Strakeline S2 / #96).

Mismatch R = |F_pred - F_ref| / F_scale with F_scale = ½ ρ U² D.
Flag when RMS(R) ≥ κ_F · max(E_interp, E_noise, ε_F); κ_F=3, ε_F=1e-2.

2.9.0: exact-circle sampling + fluid-side interpolation (interior NaN);
gate E_interp from single-grid bicubic vs fluid-quad (C_sg=1).
Never uses state['surface_force'] when prefer_field_integration=True.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np

ArrayOrCallable = Union[Any, Callable[..., Any]]

EPS_F = 1e-2
KAPPA_F = 3.0
C_SG = 1.0


@dataclass
class BodySurface:
    name: str
    center: Tuple[float, float]
    radius: float


@dataclass
class ForceFieldSpec:
    bodies: Sequence[Any]
    force_ref: ArrayOrCallable
    force_scale: ArrayOrCallable
    p_key: str = "p"
    tau_key: str = "tau"
    u_key: str = "u"
    nu: Optional[float] = None
    interp: str = "bicubic"
    e_interp: Optional[Union[float, Callable[..., float]]] = None
    C_sg: float = C_SG
    prefer_field_integration: bool = True
    name: str = "force_field"


def _eval(value: ArrayOrCallable, state: Mapping[str, Any]) -> np.ndarray:
    if callable(value):
        return np.asarray(value(state), dtype=float)
    return np.asarray(value, dtype=float)


def _as_bodies(bodies: Sequence[Any]) -> List[BodySurface]:
    out: List[BodySurface] = []
    for b in bodies:
        if isinstance(b, BodySurface):
            out.append(b)
        elif isinstance(b, Mapping):
            out.append(
                BodySurface(
                    name=str(b.get("name", "body")),
                    center=(float(b["center"][0]), float(b["center"][1])),
                    radius=float(b["radius"]),
                )
            )
        else:
            raise TypeError(f"unsupported body surface {type(b)!r}")
    if not out:
        raise ValueError("ForceFieldSpec.bodies must be non-empty")
    return out


def _grid_xy(state: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, float, float]:
    x = np.asarray(state["x"], dtype=float).reshape(-1)
    y = np.asarray(state["y"], dtype=float).reshape(-1)
    hx = float(state.get("hx", x[1] - x[0] if x.size > 1 else 1.0))
    hy = float(state.get("hy", y[1] - y[0] if y.size > 1 else hx))
    return x, y, hx, hy


def _blank_interior(field: np.ndarray, x: np.ndarray, y: np.ndarray, bodies: Sequence[BodySurface]) -> np.ndarray:
    """Return a copy with NaN inside each body (strictly r < R)."""
    out = np.array(field, dtype=float, copy=True)
    X, Y = np.meshgrid(x, y, indexing="xy")
    interior = np.zeros(X.shape, dtype=bool)
    for b in bodies:
        interior |= (X - b.center[0]) ** 2 + (Y - b.center[1]) ** 2 < b.radius**2
    if out.ndim == 2:
        out[interior] = np.nan
    elif out.ndim == 3:
        out[:, interior] = np.nan
    elif out.ndim == 4:
        out[:, interior, :] = np.nan
    return out


def _onesided_grad(u: np.ndarray, hx: float, hy: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fluid-side gradients: centred where both neighbours finite, else one-sided.
    ``u`` is (ny, nx) possibly with NaNs.
    """
    u = np.asarray(u, dtype=float)
    finite = np.isfinite(u)
    dux = np.full_like(u, np.nan)
    duy = np.full_like(u, np.nan)
    # x-derivatives
    left = np.zeros_like(finite)
    right = np.zeros_like(finite)
    left[:, 1:] = finite[:, :-1]
    right[:, :-1] = finite[:, 1:]
    both_x = finite & left & right
    only_r = finite & right & ~left
    only_l = finite & left & ~right
    dux[:, 1:-1][both_x[:, 1:-1]] = (u[:, 2:][both_x[:, 1:-1]] - u[:, :-2][both_x[:, 1:-1]]) / (2.0 * hx)
    dux[:, :-1][only_r[:, :-1]] = (u[:, 1:][only_r[:, :-1]] - u[:, :-1][only_r[:, :-1]]) / hx
    dux[:, 1:][only_l[:, 1:]] = (u[:, 1:][only_l[:, 1:]] - u[:, :-1][only_l[:, 1:]]) / hx
    dux[finite & ~left & ~right] = 0.0
    # y-derivatives
    down = np.zeros_like(finite)
    up = np.zeros_like(finite)
    down[1:, :] = finite[:-1, :]
    up[:-1, :] = finite[1:, :]
    both_y = finite & down & up
    only_u = finite & up & ~down
    only_d = finite & down & ~up
    duy[1:-1, :][both_y[1:-1, :]] = (u[2:, :][both_y[1:-1, :]] - u[:-2, :][both_y[1:-1, :]]) / (2.0 * hy)
    duy[:-1, :][only_u[:-1, :]] = (u[1:, :][only_u[:-1, :]] - u[:-1, :][only_u[:-1, :]]) / hy
    duy[1:, :][only_d[1:, :]] = (u[1:, :][only_d[1:, :]] - u[:-1, :][only_d[1:, :]]) / hy
    duy[finite & ~down & ~up] = 0.0
    return dux, duy


def _build_tau(
    state: Mapping[str, Any],
    bodies: Sequence[BodySurface],
    *,
    nu: Optional[float],
    tau_key: str,
    u_key: str,
) -> Optional[Dict[str, np.ndarray]]:
    if tau_key in state and state[tau_key] is not None:
        raw = state[tau_key]
        if isinstance(raw, Mapping):
            return {k: np.asarray(v, dtype=float) for k, v in raw.items()}
        tau = np.asarray(raw, dtype=float)
        if tau.ndim >= 3 and tau.shape[-1] >= 3:
            return {"xx": tau[..., 0], "yy": tau[..., 1], "xy": tau[..., 2]}
    if nu is None or u_key not in state:
        return None
    x, y, hx, hy = _grid_xy(state)
    u = np.asarray(state[u_key], dtype=float)
    # u: (ny,nx,2) or (nt,ny,nx,2)
    if u.ndim == 3 and u.shape[-1] >= 2:
        ux, uy = u[..., 0], u[..., 1]
        dux_x, dux_y = _onesided_grad(ux, hx, hy)
        duy_x, duy_y = _onesided_grad(uy, hx, hy)
        return {
            "xx": float(nu) * 2.0 * dux_x,
            "yy": float(nu) * 2.0 * duy_y,
            "xy": float(nu) * (dux_y + duy_x),
        }
    if u.ndim == 4 and u.shape[-1] >= 2:
        nt = u.shape[0]
        xx = np.full(u.shape[:3], np.nan)
        yy = np.full(u.shape[:3], np.nan)
        xy = np.full(u.shape[:3], np.nan)
        for it in range(nt):
            dux_x, dux_y = _onesided_grad(u[it, ..., 0], hx, hy)
            duy_x, duy_y = _onesided_grad(u[it, ..., 1], hx, hy)
            xx[it] = float(nu) * 2.0 * dux_x
            yy[it] = float(nu) * 2.0 * duy_y
            xy[it] = float(nu) * (dux_y + duy_x)
        return {"xx": xx, "yy": yy, "xy": xy}
    return None


def _interp_at(
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    px: float,
    py: float,
    nx_hat: float,
    ny_hat: float,
    *,
    kind: str,
) -> Tuple[float, bool]:
    """
    Fluid-side interpolation at an exact wall point.

    Prefer a complete size×size stencil shifted up to 2 steps along the outward
    normal; otherwise least-squares polynomial on finite neighbours in a
    2h neighbourhood (plan near-wall rule).
    """
    hx = float(x[1] - x[0]) if x.size > 1 else 1.0
    hy = float(y[1] - y[0]) if y.size > 1 else 1.0
    ny, nx = field.shape
    # Probe slightly into the fluid so the index centre sits off the wall
    qx = px + 0.5 * hx * nx_hat
    qy = py + 0.5 * hy * ny_hat
    fi = (qx - float(x[0])) / hx
    fj = (qy - float(y[0])) / hy
    i_c = int(np.clip(np.rint(fi), 0, nx - 1))
    j_c = int(np.clip(np.rint(fj), 0, ny - 1))
    size = 4 if kind == "bicubic" else 3
    half = size // 2
    si = int(np.sign(nx_hat)) if abs(nx_hat) >= 1e-12 else 0
    sj = int(np.sign(ny_hat)) if abs(ny_hat) >= 1e-12 else 0
    if si == 0 and sj == 0:
        si = 1

    def _try_block(ic: int, jc: int) -> Optional[float]:
        i_tl = ic - half
        j_tl = jc - half
        if i_tl < 0 or j_tl < 0 or i_tl + size > nx or j_tl + size > ny:
            return None
        block = field[j_tl : j_tl + size, i_tl : i_tl + size]
        if not np.isfinite(block).all():
            return None
        tx = (px - float(x[i_tl])) / hx
        ty = (py - float(y[j_tl])) / hy
        deg = 3 if size == 4 else 2
        xs = np.arange(float(size))
        vals = [float(np.polyval(np.polyfit(xs, block[row], deg), tx)) for row in range(size)]
        return float(np.polyval(np.polyfit(xs, np.asarray(vals), deg), ty))

    for step in range(0, 3):
        ic = int(np.clip(i_c + step * si, half, nx - 1 - half))
        jc = int(np.clip(j_c + step * sj, half, ny - 1 - half))
        val = _try_block(ic, jc)
        if val is not None and np.isfinite(val):
            return val, True

    # Fallback: LS polynomial on finite fluid neighbours within 2h
    rad = 2.0
    i0 = max(0, i_c - int(np.ceil(rad + 1)))
    i1 = min(nx, i_c + int(np.ceil(rad + 1)) + 1)
    j0 = max(0, j_c - int(np.ceil(rad + 1)))
    j1 = min(ny, j_c + int(np.ceil(rad + 1)) + 1)
    pts_x, pts_y, pts_v = [], [], []
    for j in range(j0, j1):
        for i in range(i0, i1):
            if not np.isfinite(field[j, i]):
                continue
            dx = (float(x[i]) - px) / hx
            dy = (float(y[j]) - py) / hy
            if dx * dx + dy * dy <= rad * rad + 1e-12:
                pts_x.append(dx)
                pts_y.append(dy)
                pts_v.append(float(field[j, i]))
    if len(pts_v) < (6 if kind == "bicubic" else 3):
        return float("nan"), False
    X = np.asarray(pts_x)
    Y = np.asarray(pts_y)
    V = np.asarray(pts_v)
    if kind == "bicubic":
        # quadratic LS (stable near wall with sparse fluid points)
        A = np.column_stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y])
    else:
        A = np.column_stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y])
    try:
        coef, *_ = np.linalg.lstsq(A, V, rcond=None)
    except np.linalg.LinAlgError:
        return float("nan"), False
    return float(coef[0]), True  # value at (px,py) ↔ (0,0) in local coords


def _integrate_body(
    p2d: np.ndarray,
    tau: Optional[Dict[str, np.ndarray]],
    x: np.ndarray,
    y: np.ndarray,
    body: BodySurface,
    *,
    kind: str,
) -> Tuple[np.ndarray, int]:
    hx = float(x[1] - x[0]) if x.size > 1 else 1.0
    R = float(body.radius)
    M = max(64, int(np.ceil(2.0 * np.pi * R / max(hx, 1e-30))))
    ds = R * 2.0 * np.pi / M
    Fx = 0.0
    Fy = 0.0
    skipped = 0
    cx, cy = body.center
    for j in range(M):
        th = 2.0 * np.pi * j / M
        nx_h, ny_h = np.cos(th), np.sin(th)
        px, py = cx + R * nx_h, cy + R * ny_h
        pj, ok = _interp_at(p2d, x, y, px, py, nx_h, ny_h, kind=kind)
        if not ok or not np.isfinite(pj):
            skipped += 1
            continue
        txx = tyy = txy = 0.0
        if tau is not None:
            txx, okx = _interp_at(tau["xx"], x, y, px, py, nx_h, ny_h, kind=kind)
            tyy, oky = _interp_at(tau["yy"], x, y, px, py, nx_h, ny_h, kind=kind)
            txy, okxy = _interp_at(tau["xy"], x, y, px, py, nx_h, ny_h, kind=kind)
            if not (okx and oky and okxy):
                skipped += 1
                continue
        # traction: (-p I + τ) · n
        tx = -pj * nx_h + txx * nx_h + txy * ny_h
        ty = -pj * ny_h + txy * nx_h + tyy * ny_h
        Fx += tx * ds
        Fy += ty * ds
    return np.asarray([Fx, Fy], dtype=float), skipped


def integrate_force(
    state: Mapping[str, Any],
    bodies: Sequence[BodySurface],
    *,
    p_key: str = "p",
    tau_key: str = "tau",
    u_key: str = "u",
    nu: Optional[float] = None,
    kind: str = "bicubic",
    blank: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    x, y, hx, hy = _grid_xy(state)
    p = np.asarray(state[p_key], dtype=float)
    if blank:
        p = _blank_interior(p, x, y, bodies)
    tau = _build_tau(state, bodies, nu=nu, tau_key=tau_key, u_key=u_key)
    if tau is not None and blank:
        tau = {k: _blank_interior(v, x, y, bodies) for k, v in tau.items()}

    def _one(p2, tau2):
        total = np.zeros(2, dtype=float)
        skipped = 0
        per = {}
        for b in bodies:
            fb, sk = _integrate_body(p2, tau2, x, y, b, kind=kind)
            per[b.name] = fb
            total = total + fb
            skipped += sk
        return total, per, skipped

    if p.ndim == 2:
        tot, per, sk = _one(p, tau)
        return tot, {"per_body": per, "n_skipped": sk, "kind": kind}
    # (nt, ny, nx)
    nt = p.shape[0]
    out = np.zeros((nt, 2), dtype=float)
    skipped = 0
    per_series = {b.name: np.zeros((nt, 2)) for b in bodies}
    for it in range(nt):
        tau_it = None if tau is None else {k: v[it] for k, v in tau.items()}
        tot, per, sk = _one(p[it], tau_it)
        out[it] = tot
        skipped += sk
        for name, fb in per.items():
            per_series[name][it] = fb
    return out, {"per_body": per_series, "n_skipped": skipped, "kind": kind}


def evaluate_force_field(
    state: Mapping[str, Any],
    specs: Sequence[ForceFieldSpec],
    *,
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    del constants
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        bodies = _as_bodies(spec.bodies)
        # Gate path: never honour surface_force when prefer_field_integration
        f_pred, meta = integrate_force(
            state,
            bodies,
            p_key=spec.p_key,
            tau_key=spec.tau_key,
            u_key=spec.u_key,
            nu=spec.nu,
            kind="bicubic",
            blank=True,
        )
        f_quad, _ = integrate_force(
            state,
            bodies,
            p_key=spec.p_key,
            tau_key=spec.tau_key,
            u_key=spec.u_key,
            nu=spec.nu,
            kind="fluid_quad",
            blank=True,
        )
        f_ref = np.asarray(_eval(spec.force_ref, state), dtype=float)
        f_scale = np.asarray(_eval(spec.force_scale, state), dtype=float)
        if f_pred.ndim == 1:
            f_pred = f_pred.reshape(1, -1)
            f_quad = f_quad.reshape(1, -1)
        if f_ref.ndim == 1:
            f_ref = np.broadcast_to(f_ref, f_pred.shape).copy()
        if np.ndim(f_scale) == 0:
            scales = np.full(f_pred.shape[0], float(f_scale))
            scale0 = float(f_scale)
        else:
            scales = np.asarray(f_scale, dtype=float).reshape(-1)
            if scales.size == 1:
                scales = np.full(f_pred.shape[0], float(scales[0]))
            scale0 = float(np.mean(np.abs(scales))) or 1.0

        R = np.linalg.norm(f_pred - f_ref, axis=-1) / np.maximum(np.abs(scales), 1e-30)
        rms_R = float(np.sqrt(np.mean(R**2)))

        if spec.e_interp is not None:
            e_interp = float(_eval(spec.e_interp, state)) if callable(spec.e_interp) else float(spec.e_interp)
        else:
            dF = np.linalg.norm(f_pred - f_quad, axis=-1)
            e_interp = float(spec.C_sg) * float(np.sqrt(np.mean(dF**2))) / max(abs(scale0), 1e-30)

        e_noise = float(np.sqrt(np.mean(np.diff(R) ** 2))) * 0.5 if R.size >= 3 else 0.0
        e_floor = max(e_interp, e_noise, float(EPS_F))
        flagged = bool(rms_R + 1e-12 >= float(KAPPA_F) * e_floor)
        rows.append(
            {
                "name": spec.name,
                "force_pred": f_pred,
                "force_ref": f_ref,
                "force_scale": scales,
                "relative_mismatch": rms_R,
                "mismatch_series": R,
                "error_floor": e_floor,
                "E_interp": e_interp,
                "E_noise": e_noise,
                "flagged": flagged,
                "kappa": KAPPA_F,
                "C_sg": float(spec.C_sg),
                "n_skipped": int(meta.get("n_skipped", 0)),
                "per_body_force_pred": meta.get("per_body"),
                "prefer_field_integration": bool(spec.prefer_field_integration),
            }
        )
    return rows


def attach_force_field_residuals(
    residuals: MutableMapping[str, Any],
    state: Mapping[str, Any],
    *,
    force_field_specs: Sequence[Any],
    constants: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    specs = []
    for s in force_field_specs:
        if isinstance(s, ForceFieldSpec):
            specs.append(s)
        else:
            d = dict(s)
            specs.append(ForceFieldSpec(**d))
    rows = evaluate_force_field(state, specs, constants=constants)
    bucket = residuals.setdefault("force_field", {})
    for row in rows:
        ratio = float(row["relative_mismatch"]) / max(float(row["error_floor"]) / KAPPA_F, 1e-30)
        bucket[row["name"]] = np.asarray([ratio], dtype=float)
        row["residual_key"] = f"force_field/{row['name']}"
        row["ratio"] = ratio
    return rows


__all__ = [
    "BodySurface",
    "ForceFieldSpec",
    "EPS_F",
    "KAPPA_F",
    "C_SG",
    "integrate_force",
    "evaluate_force_field",
    "attach_force_field_residuals",
]
