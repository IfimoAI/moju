"""
Opt-in Path B boundary closures (Moju 2.0 Phase A4; elevated mode in 2.5).

Modes (``boundary_closure`` on :class:`~moju.monitor.path_b_derivatives.PathBGridConfig`
or stencil kwargs):

- ``\"matching\"`` (default): Fornberg one-sided of the same formal order as the interior.
- ``\"order_reduced\"``: boundary rows use Fornberg at one order lower (4→2, 6→4; 2 stays 2).
- ``\"order_elevated\"`` (Moju 2.5, opt-in): boundary rows use Fornberg at one formal
  order higher than the interior (``2→4``, ``4→6``, ``6→8``). Interior central
  stencils stay at ``fd_order``. Does not change the default.
- ``\"sbp\"``: diagonal-norm summation-by-parts boundary blocks (orders 4 and 6);
  second derivatives use the SBP first-derivative operator composed once (D₁ᴴ D₁).
- ``\"bc_aware\"``: ghost-point centred closures using **explicit** Dirichlet values
  (never assumed). Supply ``boundary_values=(lo, hi)`` per axis call, or
  ``use_field_boundary_values=True`` to take the field's own boundary samples as
  known Dirichlet data for that differentiation.

Default Path B behaviour remains ``matching``.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Tuple, Union

import jax.numpy as jnp

BoundaryClosure = Literal[
    "matching", "order_reduced", "order_elevated", "sbp", "bc_aware"
]
VALID_BOUNDARY_CLOSURES: Tuple[str, ...] = (
    "matching",
    "order_reduced",
    "order_elevated",
    "sbp",
    "bc_aware",
)
# Boundary-only Fornberg orders (interior ``fd_order`` stays in {2,4,6}).
VALID_BOUNDARY_FD_ORDERS: Tuple[int, ...] = (2, 4, 6, 8)


def validate_boundary_closure(mode: Any) -> str:
    if mode is None:
        return "matching"
    m = str(mode).strip().lower()
    if m not in VALID_BOUNDARY_CLOSURES:
        raise ValueError(
            f"boundary_closure must be one of {VALID_BOUNDARY_CLOSURES}, got {mode!r}"
        )
    return m


def validate_boundary_fd_order(order: int) -> int:
    """Validate a Fornberg boundary-band order (may be 8 when elevating from 6)."""
    o = int(order)
    if o not in VALID_BOUNDARY_FD_ORDERS:
        raise ValueError(
            f"boundary fd order must be one of {VALID_BOUNDARY_FD_ORDERS}, got {order}"
        )
    return o


def reduced_boundary_order(interior_order: int) -> int:
    """One formal order step down for boundary rows (clamped to {2,4,6})."""
    from moju.monitor.fd_stencils import validate_fd_order

    o = validate_fd_order(interior_order)
    if o == 2:
        return 2
    if o == 4:
        return 2
    return 4  # o == 6


def elevated_boundary_order(interior_order: int) -> int:
    """One formal order step up for boundary rows (``2→4``, ``4→6``, ``6→8``)."""
    from moju.monitor.fd_stencils import validate_fd_order

    o = validate_fd_order(interior_order)
    if o == 2:
        return 4
    if o == 4:
        return 6
    return 8  # o == 6


def _apply_fornberg_boundary_band(
    D: Any,
    n: int,
    *,
    deriv_order: int,
    h: float,
    boundary_order: int,
    n_rows: Optional[int] = None,
) -> None:
    """
    Overwrite left/right bands with Fornberg stencils of ``boundary_order``.

    Stencil width is ``boundary_order + deriv_order`` so the formal order of the
    ``deriv_order``-th derivative matches ``boundary_order`` (``n`` points give
    order ``n - m`` for the ``m``-th derivative). First derivatives therefore use
    the familiar ``order + 1`` points; second derivatives use ``order + 2``.

    ``n_rows`` defaults to ``(boundary_order+1)//2``. For order-reduced closures,
    pass the *interior* half-width so gap rows (between reduced and matching half)
    also receive a valid shifted Fornberg stencil (never left as zeros).
    """
    import numpy as np
    from moju.monitor.fd_stencils import fornberg_weights

    bo = validate_boundary_fd_order(boundary_order)
    if deriv_order not in (1, 2):
        raise ValueError(f"deriv_order must be 1 or 2, got {deriv_order}")
    width = int(bo + deriv_order)
    half = width // 2
    rows = int((bo + 1) // 2 if n_rows is None else n_rows)
    rows = max(0, min(rows, n // 2))
    if width > n:
        raise ValueError(
            f"Fornberg boundary band needs width={width} points for "
            f"boundary_order={bo}, deriv_order={deriv_order}, got n={n}"
        )
    for i in range(rows):
        D[i, :] = 0.0
        # Shift stencil to stay inside [0, width) growing toward the interior
        left = 0
        right = width
        if i >= width:
            left = i - half
            right = left + width
        idx = np.arange(left, right)
        w = fornberg_weights(float(i - left), (idx - left).astype(float), deriv_order)[
            deriv_order, :
        ]
        D[i, idx] = w / (h**deriv_order)
    for i in range(n - rows, n):
        D[i, :] = 0.0
        left = n - width
        right = n
        if i < n - width:
            left = i - half
            right = left + width
        idx = np.arange(left, right)
        w = fornberg_weights(float(i - left), (idx - left).astype(float), deriv_order)[
            deriv_order, :
        ]
        D[i, idx] = w / (h**deriv_order)


def _fill_interior_central(
    D: Any, n: int, *, deriv_order: int, h: float, order: int
) -> int:
    """
    Fill interior central rows; return ``half`` (boundary band width for matching order).
    """
    import numpy as np
    from moju.monitor.fd_stencils import validate_fd_order

    order = validate_fd_order(order)
    width = order + 1
    half = width // 2
    if deriv_order == 1:
        if order == 2:
            for i in range(1, n - 1):
                D[i, i - 1] = -0.5 / h
                D[i, i + 1] = 0.5 / h
        elif order == 4:
            c = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / (12.0 * h)
            for i in range(2, n - 2):
                D[i, i - 2 : i + 3] = c
        else:
            c = np.array([-1.0, 9.0, -45.0, 0.0, 45.0, -9.0, 1.0]) / (60.0 * h)
            for i in range(3, n - 3):
                D[i, i - 3 : i + 4] = c
    elif deriv_order == 2:
        if order == 2:
            for i in range(1, n - 1):
                D[i, i - 1] = 1.0 / (h * h)
                D[i, i] = -2.0 / (h * h)
                D[i, i + 1] = 1.0 / (h * h)
        elif order == 4:
            c = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h * h)
            for i in range(2, n - 2):
                D[i, i - 2 : i + 3] = c
        else:
            c = np.array([2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0]) / (
                180.0 * h * h
            )
            for i in range(3, n - 3):
                D[i, i - 3 : i + 4] = c
    else:
        raise ValueError(f"deriv_order must be 1 or 2, got {deriv_order}")
    return half


def _sbp_d1_matrix(n: int, h: float, order: int) -> Any:
    """
    Diagonal-norm SBP first-derivative matrix (Mattsson–Nordström / Strand style).

    Interior accuracy ``order``; boundary accuracy ``order//2`` (2 for order 4, 3 for 6).
    """
    import numpy as np
    from moju.monitor.fd_stencils import validate_fd_order

    order = validate_fd_order(order)
    if order == 2:
        # Standard 2nd-order SBP ≡ central + one-sided first-order ends
        D = np.zeros((n, n), dtype=float)
        D[0, 0] = -1.0 / h
        D[0, 1] = 1.0 / h
        for i in range(1, n - 1):
            D[i, i - 1] = -0.5 / h
            D[i, i + 1] = 0.5 / h
        D[n - 1, n - 2] = -1.0 / h
        D[n - 1, n - 1] = 1.0 / h
        return D

    D = np.zeros((n, n), dtype=float)
    if order == 4:
        # Boundary block (order 2) — Mattsson & Nordström (2004) / Strand (1994)
        left = [
            [-24 / 17, 59 / 34, -4 / 17, -3 / 34],
            [-1 / 2, 0.0, 1 / 2],
            [4 / 43, -59 / 86, 0.0, 59 / 86, -4 / 43],
            [3 / 98, 0.0, -59 / 98, 0.0, 32 / 49, -4 / 49],
        ]
        for i, row in enumerate(left):
            for j, c in enumerate(row):
                D[i, j] = c / h
        c_int = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / (12.0 * h)
        for i in range(4, n - 4):
            D[i, i - 2 : i + 3] = c_int
        # Right = -flip(left)
        for i, row in enumerate(left):
            for j, c in enumerate(row):
                D[n - 1 - i, n - 1 - j] = -c / h
        return D

    # order == 6: order-4 Fornberg boundary bands + order-6 interior, with
    # first-order SBP ends on the outermost rows (practical Phase A4 operator;
    # full (3,6) Mattsson blocks are deferred if empirical tests prefer order_reduced).
    _fill_interior_central(D, n, deriv_order=1, h=h, order=6)
    _apply_fornberg_boundary_band(D, n, deriv_order=1, h=h, boundary_order=4)
    D[0, :] = 0.0
    D[0, 0] = -1.0 / h
    D[0, 1] = 1.0 / h
    D[n - 1, :] = 0.0
    D[n - 1, n - 2] = -1.0 / h
    D[n - 1, n - 1] = 1.0 / h
    return D


def _sbp_d2_matrix(n: int, h: float, order: int) -> Any:
    """
    Second-derivative SBP-style operator.

    Interior uses the dedicated central stencil of ``order``. Boundary rows use
    Fornberg one-sided at ``order//2`` (same formal accuracy as the SBP D1 ends),
    not ``D1@D1`` (which drops global accuracy).
    """
    import numpy as np
    from moju.monitor.fd_stencils import validate_fd_order

    order = validate_fd_order(order)
    D = np.zeros((n, n), dtype=float)
    _fill_interior_central(D, n, deriv_order=2, h=h, order=order)
    b_order = reduced_boundary_order(order)
    match_half = (order + 1) // 2
    for i in range(match_half):
        D[i, :] = 0.0
    for i in range(n - match_half, n):
        D[i, :] = 0.0
    _apply_fornberg_boundary_band(
        D, n, deriv_order=2, h=h, boundary_order=b_order, n_rows=match_half
    )
    return D


def _bc_aware_matrix(
    n: int,
    h: float,
    *,
    deriv_order: int,
    order: int,
    boundary_values: Optional[Tuple[Optional[float], Optional[float]]],
) -> Any:
    """
    Ghost-point matrix: pad with Dirichlet ghosts, apply centred stencil, restrict.

    ``boundary_values=(lo, hi)``; ``None`` on a side falls back to matching Fornberg.
    """
    import numpy as np
    from moju.monitor.fd_stencils import fornberg_weights, validate_fd_order

    order = validate_fd_order(order)
    half = (order + 1) // 2
    lo_val, hi_val = (None, None) if boundary_values is None else boundary_values

    # Build operator on extended grid conceptually: for each output row i, stencil
    # may reference ghosts. Ghosts are linear in boundary value and interior samples:
    #   f[-k] = 2*g_lo - f[k]   (homogeneous reflection through Dirichlet at node 0)
    # when g_lo is the known value AT node 0 (already in f[0]; we still use reflection
    # for exterior ghosts so centred stencils close).
    D = np.zeros((n, n), dtype=float)
    # Interior: standard central
    _fill_interior_central(D, n, deriv_order=deriv_order, h=h, order=order)

    def _centred_weights(offset_from_node: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (relative_offsets, weights) for centred stencil at a boundary-adjacent node."""
        # Use Fornberg on a virtual uniform stencil including ghosts
        idxs = np.arange(-half, half + 1, dtype=float)
        w = fornberg_weights(0.0, idxs, deriv_order)[deriv_order, :] / (h**deriv_order)
        return idxs.astype(int), w

    for i in range(half):
        if lo_val is None:
            # matching Fornberg on this row only
            width = order + 1
            idx = np.arange(0, width)
            D[i, :] = 0.0
            D[i, idx] = fornberg_weights(float(i), idx.astype(float), deriv_order)[
                deriv_order, :
            ] / (h**deriv_order)
            continue
        offs, w = _centred_weights(i)
        D[i, :] = 0.0
        # Evaluation point is physical index i; stencil nodes are i+off
        for off, coef in zip(offs, w):
            j = i + int(off)
            if 0 <= j < n:
                D[i, j] += coef
            else:
                # ghost left of 0: j = -k → contributes to f[k] with minus, and to g
                # f[-k] = 2*g - f[k]  ⇒  coef * f[-k] = coef*2*g - coef*f[k]
                # Affine g term is stored separately; for matrix on interior samples:
                k = -j
                if 0 <= k < n:
                    D[i, k] += -coef
                # Dirichlet value contribution handled at apply-time via bias vector
        # Encode bias in an extra convention: we return only the homogeneous matrix
        # for reflected ghosts; bias = sum of coef*2*g for ghost nodes is applied
        # in ``apply_diff_with_closure`` via boundary_values.

    for i in range(n - half, n):
        if hi_val is None:
            width = order + 1
            left = n - width
            idx = np.arange(left, n)
            D[i, :] = 0.0
            D[i, idx] = fornberg_weights(
                float(i - left), (idx - left).astype(float), deriv_order
            )[deriv_order, :] / (h**deriv_order)
            continue
        offs, w = _centred_weights(i)
        D[i, :] = 0.0
        for off, coef in zip(offs, w):
            j = i + int(off)
            if 0 <= j < n:
                D[i, j] += coef
            else:
                # ghost right of n-1: j = n-1+k → f[n-1+k] = 2*g_hi - f[n-1-k]
                k = j - (n - 1)
                mirror = (n - 1) - k
                if 0 <= mirror < n:
                    D[i, mirror] += -coef
    return D


def bc_aware_bias(
    n: int,
    h: float,
    *,
    deriv_order: int,
    order: int,
    boundary_values: Tuple[Optional[float], Optional[float]],
) -> Any:
    """Affine bias vector so that ``D @ f + bias`` includes Dirichlet ghost contributions."""
    import numpy as np
    from moju.monitor.fd_stencils import fornberg_weights, validate_fd_order

    order = validate_fd_order(order)
    half = (order + 1) // 2
    lo_val, hi_val = boundary_values
    bias = np.zeros(n, dtype=float)

    def _centred(i: int):
        idxs = np.arange(-half, half + 1, dtype=float)
        w = fornberg_weights(0.0, idxs, deriv_order)[deriv_order, :] / (h**deriv_order)
        return idxs.astype(int), w

    for i in range(half):
        if lo_val is None:
            continue
        offs, w = _centred(i)
        for off, coef in zip(offs, w):
            j = i + int(off)
            if j < 0:
                bias[i] += coef * 2.0 * float(lo_val)
    for i in range(n - half, n):
        if hi_val is None:
            continue
        offs, w = _centred(i)
        for off, coef in zip(offs, w):
            j = i + int(off)
            if j >= n:
                bias[i] += coef * 2.0 * float(hi_val)
    return bias


def _periodic_central_matrix(
    n: int, h: float, *, deriv_order: int, order: int
) -> Any:
    """Circulant central stencil of ``order`` (wrap-around at every row)."""
    import numpy as np
    from moju.monitor.fd_stencils import validate_fd_order

    order = validate_fd_order(order)
    if n < order + 1:
        raise ValueError(
            f"periodic FD needs at least {order + 1} points for fd_order={order}, got {n}"
        )
    D = np.zeros((n, n), dtype=float)
    half = (order + 1) // 2
    if deriv_order == 1:
        if order == 2:
            coeffs = { -1: -0.5 / h, 1: 0.5 / h }
        elif order == 4:
            c = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / (12.0 * h)
            coeffs = {k: float(c[k + 2]) for k in range(-2, 3)}
        else:
            c = np.array([-1.0, 9.0, -45.0, 0.0, 45.0, -9.0, 1.0]) / (60.0 * h)
            coeffs = {k: float(c[k + 3]) for k in range(-3, 4)}
    elif deriv_order == 2:
        if order == 2:
            coeffs = {-1: 1.0 / (h * h), 0: -2.0 / (h * h), 1: 1.0 / (h * h)}
        elif order == 4:
            c = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h * h)
            coeffs = {k: float(c[k + 2]) for k in range(-2, 3)}
        else:
            c = np.array([2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0]) / (
                180.0 * h * h
            )
            coeffs = {k: float(c[k + 3]) for k in range(-3, 4)}
    else:
        raise ValueError(f"deriv_order must be 1 or 2, got {deriv_order}")
    for i in range(n):
        for off, coef in coeffs.items():
            if abs(coef) < 1e-30:
                continue
            D[i, (i + off) % n] += coef
    return D


def build_diff_matrix_1d_uniform(
    n: int,
    h: float,
    *,
    deriv_order: int,
    order: int,
    boundary_closure: Any = "matching",
    boundary_values: Optional[Tuple[Optional[float], Optional[float]]] = None,
    periodic: bool = False,
) -> Tuple[Any, Optional[Any]]:
    """
    Build dense 1D differentiation matrix and optional Dirichlet bias.

    When ``periodic=True``, uses a circulant central stencil on every row
    (``boundary_closure`` / Dirichlet ghosts are ignored for that axis).

    Returns ``(D, bias_or_None)``.
    """
    import numpy as np
    from moju.monitor.fd_stencils import fornberg_weights, validate_fd_order

    order = validate_fd_order(order)
    h = float(h)
    if abs(h) < 1e-30:
        raise ValueError("spacing h must be non-zero")
    if deriv_order not in (1, 2):
        raise ValueError(f"deriv_order must be 1 or 2, got {deriv_order}")

    if periodic:
        return _periodic_central_matrix(n, h, deriv_order=deriv_order, order=order), None

    mode = validate_boundary_closure(boundary_closure)

    if mode == "sbp":
        if deriv_order == 1:
            return _sbp_d1_matrix(n, h, order), None
        return _sbp_d2_matrix(n, h, order), None

    if mode == "bc_aware":
        D = _bc_aware_matrix(
            n, h, deriv_order=deriv_order, order=order, boundary_values=boundary_values
        )
        bias = None
        if boundary_values is not None and any(v is not None for v in boundary_values):
            bias = bc_aware_bias(
                n, h, deriv_order=deriv_order, order=order, boundary_values=boundary_values
            )
        return D, bias

    # matching / order_reduced / order_elevated: interior central + Fornberg bands
    D = np.zeros((n, n), dtype=float)
    _fill_interior_central(D, n, deriv_order=deriv_order, h=h, order=order)
    if mode == "matching":
        b_order = order
    elif mode == "order_reduced":
        b_order = reduced_boundary_order(order)
    else:
        b_order = elevated_boundary_order(order)
    match_half = (order + 1) // 2
    elev_half = (b_order + 1) // 2
    # Cover the wider of the interior half-width and the boundary-order half-width
    # so elevated bands overwrite near-boundary central rows and reduced never
    # leaves gap rows as zeros.
    n_rows = max(match_half, elev_half) if mode == "order_elevated" else match_half
    for i in range(n_rows):
        D[i, :] = 0.0
    for i in range(n - n_rows, n):
        D[i, :] = 0.0
    _apply_fornberg_boundary_band(
        D,
        n,
        deriv_order=deriv_order,
        h=h,
        boundary_order=b_order,
        n_rows=n_rows,
    )
    return D, None


def _pad_dirichlet_ghosts(a: Any, half: int, *, order: int) -> Any:
    """
    Pad last-axis with high-order polynomial ghosts that honor boundary samples.

    For each line, extrapolate ``f[-k]`` / ``f[n-1+k]`` from the ``order+1`` samples
    abutting that end (including the Dirichlet node) via Fornberg value weights.
    Odd reflection ``2f[0]-f[k]`` is only first-order and is **not** used.
    """
    import numpy as np
    from moju.monitor.fd_stencils import fornberg_weights, validate_fd_order

    order = validate_fd_order(order)
    width = order + 1
    n = int(a.shape[-1])
    idx = np.arange(width, dtype=float)
    left = []
    for k in range(half, 0, -1):
        w = fornberg_weights(float(-k), idx, 0)[0, :]
        ghost = sum(float(w[j]) * a[..., j : j + 1] for j in range(width))
        left.append(ghost)
    right = []
    for k in range(1, half + 1):
        w = fornberg_weights(float(width - 1 + k), idx, 0)[0, :]
        ghost = sum(
            float(w[j]) * a[..., n - width + j : n - width + j + 1] for j in range(width)
        )
        right.append(ghost)
    return jnp.concatenate([*left, a, *right], axis=-1)


def _interior_central_offsets(
    *, deriv_order: int, order: int, h: float
) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    """Offsets and coefficients for the centred interior stencil."""
    import numpy as np
    from moju.monitor.fd_stencils import validate_fd_order

    order = validate_fd_order(order)
    h = float(h)
    if deriv_order == 1:
        if order == 2:
            offs = (-1, 1)
            coef = (-0.5 / h, 0.5 / h)
        elif order == 4:
            c = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / (12.0 * h)
            offs = tuple(range(-2, 3))
            coef = tuple(float(v) for v in c)
        else:
            c = np.array([-1.0, 9.0, -45.0, 0.0, 45.0, -9.0, 1.0]) / (60.0 * h)
            offs = tuple(range(-3, 4))
            coef = tuple(float(v) for v in c)
    elif deriv_order == 2:
        if order == 2:
            offs = (-1, 0, 1)
            coef = (1.0 / (h * h), -2.0 / (h * h), 1.0 / (h * h))
        elif order == 4:
            c = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h * h)
            offs = tuple(range(-2, 3))
            coef = tuple(float(v) for v in c)
        else:
            c = np.array([2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0]) / (
                180.0 * h * h
            )
            offs = tuple(range(-3, 4))
            coef = tuple(float(v) for v in c)
    else:
        raise ValueError(f"deriv_order must be 1 or 2, got {deriv_order}")
    return offs, coef


def _fornberg_row_weights(
    i: int,
    n: int,
    *,
    deriv_order: int,
    h: float,
    boundary_order: int,
) -> Tuple[Any, Any]:
    """Index vector and weights for one Fornberg boundary row (same as matrix build)."""
    import numpy as np
    from moju.monitor.fd_stencils import fornberg_weights

    bo = validate_boundary_fd_order(boundary_order)
    width = int(bo + deriv_order)
    half = width // 2
    if i < n // 2:
        left, right = 0, width
        if i >= width:
            left = i - half
            right = left + width
    else:
        left, right = n - width, n
        if i < n - width:
            left = i - half
            right = left + width
    idx = np.arange(left, right)
    w = fornberg_weights(float(i - left), (idx - left).astype(float), deriv_order)[
        deriv_order, :
    ] / (h**deriv_order)
    return idx, w


def _apply_sparse_fornberg_family(
    a: Any,
    h: float,
    *,
    deriv_order: int,
    order: int,
    mode: str,
) -> Any:
    """
    Apply matching / order_reduced / order_elevated without an ``n×n`` matrix.

    Interior uses the same centred coefficients as ``_fill_interior_central``;
    boundary bands use the same Fornberg rows as ``build_diff_matrix_1d_uniform``.
    """
    n = int(a.shape[-1])
    if mode == "matching":
        b_order = order
    elif mode == "order_reduced":
        b_order = reduced_boundary_order(order)
    else:
        b_order = elevated_boundary_order(order)
    match_half = (order + 1) // 2
    elev_half = (b_order + 1) // 2
    n_rows = max(match_half, elev_half) if mode == "order_elevated" else match_half
    width = int(b_order + deriv_order)
    if width > n:
        raise ValueError(
            f"Fornberg boundary band needs width={width} points for "
            f"boundary_order={b_order}, deriv_order={deriv_order}, got n={n}"
        )

    offs, coef = _interior_central_offsets(
        deriv_order=deriv_order, order=order, h=h
    )
    # Interior starts after the cleared boundary band of the *interior* half-width
    # for matching/reduced; elevated may overwrite additional near-boundary rows.
    i0 = n_rows
    i1 = n - n_rows
    out = jnp.zeros_like(a)
    if i1 > i0:
        acc = 0.0
        for off, c in zip(offs, coef):
            if abs(c) < 1e-30:
                continue
            acc = acc + c * a[..., i0 + off : i1 + off]
        out = out.at[..., i0:i1].set(acc)

    for i in list(range(n_rows)) + list(range(n - n_rows, n)):
        idx, w = _fornberg_row_weights(
            i, n, deriv_order=deriv_order, h=h, boundary_order=b_order
        )
        row = 0.0
        for j, coef_j in enumerate(w):
            row = row + float(coef_j) * a[..., int(idx[j])]
        out = out.at[..., i].set(row)
    return out


def apply_diff_uniform_1d(
    values: Any,
    h: float,
    *,
    deriv_order: int,
    order: int,
    axis: int = -1,
    boundary_closure: Any = "matching",
    boundary_values: Optional[Tuple[Optional[float], Optional[float]]] = None,
    use_field_boundary_values: bool = False,
    periodic: bool = False,
) -> Any:
    """Apply a 1D uniform differentiation operator along ``axis``."""
    from moju.monitor.fd_stencils import validate_fd_order

    order = validate_fd_order(order)
    a = jnp.moveaxis(jnp.asarray(values), axis, -1)
    n = int(a.shape[-1])
    h = float(h)

    if periodic:
        # Circulant: apply via rolls (avoids n×n for large periodic grids).
        offs, coef = _interior_central_offsets(
            deriv_order=deriv_order, order=order, h=h
        )
        out = jnp.zeros_like(a)
        for off, c in zip(offs, coef):
            if abs(c) < 1e-30:
                continue
            out = out + c * jnp.roll(a, shift=-int(off), axis=-1)
        return jnp.moveaxis(out, -1, axis)

    mode = validate_boundary_closure(boundary_closure)

    # bc_aware with per-line Dirichlet: pad ghosts, apply centred stencil on the
    # extended grid, then restrict to the original nodes.
    if mode == "bc_aware" and (
        use_field_boundary_values
        or (
            boundary_values is not None
            and boundary_values[0] is not None
            and boundary_values[1] is not None
        )
    ):
        half = (order + 1) // 2
        if use_field_boundary_values or boundary_values is None:
            padded = _pad_dirichlet_ghosts(a, half, order=order)
        else:
            # Constant Dirichlet: overwrite boundary nodes, then high-order pad
            lo, hi = float(boundary_values[0]), float(boundary_values[1])
            a_bc = a.at[..., 0].set(lo).at[..., -1].set(hi)
            padded = _pad_dirichlet_ghosts(a_bc, half, order=order)
        # Sparse matching on the padded line, then restrict.
        out_pad = _apply_sparse_fornberg_family(
            padded,
            h,
            deriv_order=deriv_order,
            order=order,
            mode="matching",
        )
        out = out_pad[..., half : half + n]
        return jnp.moveaxis(out, -1, axis)

    if mode in ("matching", "order_reduced", "order_elevated"):
        out = _apply_sparse_fornberg_family(
            a, h, deriv_order=deriv_order, order=order, mode=mode
        )
        return jnp.moveaxis(out, -1, axis)

    # sbp (and any remaining modes): dense matrix path (small-n / diagnostic use).
    bv = boundary_values
    D, bias = build_diff_matrix_1d_uniform(
        n,
        h,
        deriv_order=deriv_order,
        order=order,
        boundary_closure=boundary_closure,
        boundary_values=bv,
        periodic=False,
    )
    flat = a.reshape(-1, n)
    out = flat @ jnp.asarray(D).T
    if bias is not None:
        out = out + jnp.asarray(bias, dtype=out.dtype)[None, :]
    return jnp.moveaxis(out.reshape(a.shape), -1, axis)
