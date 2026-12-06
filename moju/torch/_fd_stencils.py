"""Torch FD stencils mirroring ``moju.monitor.fd_stencils`` (orders 2/4/6 + Fornberg)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch

from moju.monitor.fd_stencils import (
    DEFAULT_FD_ORDER,
    VALID_FD_ORDERS,
    _normalize_periodic_flags,
    effective_fd_order,
    validate_fd_order,
)

__all__ = [
    "DEFAULT_FD_ORDER",
    "effective_fd_order",
    "validate_fd_order",
    "diff1_uniform_torch",
    "diff2_uniform_torch",
    "diff1_nonuniform_torch",
    "diff2_nonuniform_torch",
    "laplacian_uniform_nd_torch",
]


def _diff_matrix_uniform(
    n: int,
    h: float,
    *,
    order: int,
    deriv: int,
    periodic: bool = False,
    boundary_closure: str = "matching",
) -> torch.Tensor:
    """Build via the JAX/NumPy closure path so Torch matches Path B defaults."""
    from moju.monitor.boundary_closures import build_diff_matrix_1d_uniform

    order = validate_fd_order(order)
    D, _ = build_diff_matrix_1d_uniform(
        n,
        float(h),
        deriv_order=deriv,
        order=order,
        boundary_closure=boundary_closure,
        periodic=periodic,
    )
    return torch.as_tensor(np.asarray(D), dtype=torch.float64)


def _apply_D(values: torch.Tensor, D: torch.Tensor, axis: int) -> torch.Tensor:
    a = torch.moveaxis(values, axis, -1)
    n = int(a.shape[-1])
    flat = a.reshape(-1, n).to(dtype=D.dtype)
    out = flat @ D.T
    return torch.moveaxis(out.reshape(a.shape).to(dtype=values.dtype), -1, axis)


def diff1_uniform_torch(
    values: torch.Tensor,
    h: float,
    *,
    order: int = 4,
    axis: int = -1,
    periodic: bool = False,
    boundary_closure: str = "matching",
) -> torch.Tensor:
    a = torch.as_tensor(values)
    n = int(torch.moveaxis(a, axis, -1).shape[-1])
    D = _diff_matrix_uniform(
        n,
        float(h),
        order=order,
        deriv=1,
        periodic=periodic,
        boundary_closure=boundary_closure,
    ).to(device=a.device)
    return _apply_D(a, D, axis)


def diff2_uniform_torch(
    values: torch.Tensor,
    h: float,
    *,
    order: int = 4,
    axis: int = -1,
    periodic: bool = False,
    boundary_closure: str = "matching",
) -> torch.Tensor:
    a = torch.as_tensor(values)
    n = int(torch.moveaxis(a, axis, -1).shape[-1])
    D = _diff_matrix_uniform(
        n,
        float(h),
        order=order,
        deriv=2,
        periodic=periodic,
        boundary_closure=boundary_closure,
    ).to(device=a.device)
    return _apply_D(a, D, axis)


def _diff_matrix_nonuniform(coord: torch.Tensor, *, order: int, deriv: int) -> torch.Tensor:
    from moju.monitor.fd_stencils import differentiation_matrix_1d

    # Reuse NumPy/JAX Fornberg builder (host), then to torch
    D_jax = differentiation_matrix_1d(coord.detach().cpu().numpy(), deriv_order=deriv, fd_order=order)
    return torch.as_tensor(np.asarray(D_jax), dtype=torch.float64)


def diff1_nonuniform_torch(
    values: torch.Tensor, coord: torch.Tensor, *, order: int = 4, axis: int = -1
) -> torch.Tensor:
    a = torch.as_tensor(values)
    c = torch.as_tensor(coord).reshape(-1)
    D = _diff_matrix_nonuniform(c, order=order, deriv=1).to(device=a.device)
    return _apply_D(a, D, axis)


def diff2_nonuniform_torch(
    values: torch.Tensor, coord: torch.Tensor, *, order: int = 4, axis: int = -1
) -> torch.Tensor:
    a = torch.as_tensor(values)
    c = torch.as_tensor(coord).reshape(-1)
    D = _diff_matrix_nonuniform(c, order=order, deriv=2).to(device=a.device)
    return _apply_D(a, D, axis)


def laplacian_uniform_nd_torch(
    field: torch.Tensor,
    spacings: Sequence[float],
    *,
    order: int = 4,
    periodic: Any = False,
) -> torch.Tensor:
    f = torch.as_tensor(field)
    flags = _normalize_periodic_flags(periodic, len(spacings))
    acc = torch.zeros_like(f)
    for ax, h in enumerate(spacings):
        acc = acc + diff2_uniform_torch(
            f, float(h), order=order, axis=ax, periodic=flags[ax]
        )
    return acc
