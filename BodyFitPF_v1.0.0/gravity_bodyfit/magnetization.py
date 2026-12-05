"""Cell-centered integral-equation magnetization on Q1/Q2 hexahedra.

For constant M per cell, div(M)=0 in its interior: the magnetic potential is
the surface integral of (M.n)/(4*pi*R). Differentiating gives an internal H
operator INCLUDING the self term. No exterior dipole Hessian is used at r=0.
This is a collocation discretization, not a cell-volume-averaged demag tensor.

Linear material response with prescribed remanence. The internal surface integral includes self-action and uses center collocation, not volume averaging.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial.transform import Rotation
from .forward import MU0
from .mapped_geometry import (
    mapped_quality,
    mapped_surface_quadrature,
    mapped_centres,
    degree_of,
)


def susceptibility(principal, angles_deg=(0, 0, 0)):
    """SUSCEPTIBILITY rotates material principal susceptibilities.

    Notes:
        Material axes are independent of cell directions. The rotation is
        active extrinsic xyz, mapping material coordinates to physical axes.
    Input:
        principal   Three finite dimensionless SI susceptibilities > -1.
        angles_deg  Three xyz Euler angles in degrees; default (0, 0, 0).
    Output:
        Symmetric (3, 3) tensor Q @ diag(principal) @ Q.T.
        Eigenvalues of I + chi are positive; experiments use positive chi.
    Update records:
        Tao Chen    05-Dec-2026    Documented rotation and permeability limits.
    See also: solve_magnetization.
    """
    principal = np.asarray(principal, float)
    if (
        principal.shape != (3,)
        or not np.all(np.isfinite(principal))
        or np.min(principal) <= -1
    ):
        raise ValueError("Three finite principal susceptibilities > -1 required")
    angles_deg = np.asarray(angles_deg, float)
    if angles_deg.shape != (3,) or not np.all(np.isfinite(angles_deg)):
        raise ValueError("Three finite xyz rotation angles required")
    q = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    return q @ np.diag(principal) @ q.T


def tensors(chi, n):
    """Broadcast scalar, cellwise scalar or tensor susceptibility to (n, 3, 3).

    chi is dimensionless SI. Finite symmetric tensors with positive definite
    permeability I + chi are required. A shape (n,) input means n isotropic
    cell values, not material principal values; use susceptibility for the latter.
    """
    c = np.asarray(chi, float)
    if c.ndim == 0:
        c = np.broadcast_to(float(c) * np.eye(3), (n, 3, 3)).copy()
    elif c.shape == (n,):
        c = c[:, None, None] * np.eye(3)
    else:
        c = np.broadcast_to(c, (n, 3, 3)).copy()
    if not np.all(np.isfinite(c)) or not np.allclose(
        c, c.transpose(0, 2, 1), atol=1e-13, rtol=1e-12
    ):
        raise ValueError("Finite symmetric susceptibility tensors required")
    if np.any(np.linalg.eigvalsh(c) <= -1):
        raise ValueError("Permeability must be positive definite")
    return c


def demag_operator(
    cells, order=10, max_memory_mb=512, refine_near=True, near_atol=1e-8
):
    """DEMAG_OPERATOR assembles the internal surface-integral operator.

    Notes:
        H_demag = D M at mapped cell centers, including each cell's self term.
        Magnetization is cellwise constant. This is center collocation.
        Dense storage is 72*ncell^2 bytes before temporary arrays and overhead.
    Input:
        cells          (ncell, 8, 3) or (ncell, 27, 3) nodes, m.
        order          Base face Gauss order per direction; default 10.
        max_memory_mb  Approximate working-memory limit, decimal MB; default 512.
        refine_near    Increase face order for near pairs; default True.
        near_atol      Absolute dimensionless H/M block tolerance; default 1e-8.
    Output:
        (D, info): D is (3*ncell, 3*ncell), with adjacent xyz entries per cell.
        info records assembly time, storage, near-pair work and trace checks.
        Far pairs retain the base order and require independent order checks.
    Update records:
        Tao Chen    05-Dec-2026    Documented self-action and resource limits.
    See also: solve_magnetization, mapped_surface_quadrature.
    """
    if (
        isinstance(order, (bool, np.bool_))
        or not isinstance(order, (int, np.integer))
        or order < 1
    ):
        raise ValueError("Surface quadrature order must be a positive integer")
    if not np.isfinite(max_memory_mb) or max_memory_mb <= 0:
        raise ValueError("Memory limit must be finite and positive")
    if not np.isfinite(near_atol) or near_atol <= 0:
        raise ValueError("Near-pair tolerance must be finite and positive")
    c = np.asarray(cells, float)
    degree_of(c)
    n = len(c)
    if n == 0:
        raise ValueError("At least one magnetic cell is required")
    mapped_quality(c)
    needed = (
        9 * n * n * 8
        + max(1, n) * 6 * order**2 * 3 * 8 * 2
        + 32 * 12 * 6 * order**2 * 3 * 8 * 3
        + (24 * 6 * 56**2 * 3 * 8 * 5 if refine_near else 0)
    ) / 1e6
    if needed > max_memory_mb:
        raise MemoryError(
            f"Demag operator needs about {needed:.1f} MB; limit {max_memory_mb}"
        )
    surface_quadrature = mapped_surface_quadrature
    start = time.perf_counter()
    q, area = surface_quadrature(c, order)
    centres = mapped_centres(c)
    d = np.empty((n, 3, n, 3))
    for i in range(0, n, 12):
        for j in range(0, n, 32):
            r = q[None, j : j + 32] - centres[i : i + 12, None, None, :]
            r2 = np.sum(r * r, axis=-1)
            if np.any(r2 == 0):
                raise ValueError("Collocation centre lies on a source face")
            kernel = -r / r2[..., None] ** 1.5 / (4 * np.pi)
            d[i : i + 12, :, j : j + 32, :] = np.einsum(
                "ocqi,cqj->oicj", kernel, area[j : j + 32], optimize=True
            )
    refinements = 0
    max_order = order
    max_change = 0.0
    if refine_near:
        # Reintegrate geometrically near pairs, including the self term. The
        # criterion is componentwise absolute error in dimensionless H/M.
        # Far pairs retain the base order and are checked by independent runs.
        radius = np.max(np.linalg.norm(c - centres[:, None, :], axis=-1), axis=1)
        levels = sorted(set([order + 4, order + 10, 28, 40, 56, 80, 112]))
        levels = [qorder for qorder in levels if qorder > order]
        for i, point in enumerate(centres):
            near = np.where(np.linalg.norm(centres - point, axis=1) < 2.5 * radius)[0]
            previous = d[i, :, near, :].copy()
            for qorder in levels:
                if not len(near):
                    break
                current = np.empty((len(near), 3, 3))
                near_chunk = max(1, min(24, int(24 * (56 / qorder) ** 2)))
                for start_near in range(0, len(near), near_chunk):
                    indices = near[start_near : start_near + near_chunk]
                    qn, an = surface_quadrature(c[indices], qorder)
                    rr = qn - point
                    radius2 = np.sum(rr * rr, axis=-1)
                    current[start_near : start_near + near_chunk] = -np.einsum(
                        "cqi,cqj->cij",
                        rr / radius2[..., None] ** 1.5,
                        an,
                        optimize=True,
                    ) / (4 * np.pi)
                change = np.max(abs(current - previous), axis=(1, 2))
                good = change <= near_atol
                max_order = max(max_order, qorder)
                refinements += len(near)
                if np.any(good):
                    max_change = max(max_change, float(change[good].max()))
                d[i, :, near, :] = current
                near = near[~good]
                previous = current[~good]
            if len(near):
                raise RuntimeError(
                    f"Near-pair surface integration did not converge: target {i}, sources {near.tolist()}, final difference {change.max()}"
                )
    d = d.reshape(3 * n, 3 * n)
    diagonal = np.array([d[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] for k in range(n)])
    traces = np.trace(d.reshape(n, 3, n, 3), axis1=1, axis2=3)
    return d, dict(
        order=order,
        geometry_degree=degree_of(c),
        near_refinement=refine_near,
        max_surface_order=max_order,
        near_pair_evaluations=refinements,
        max_accepted_near_change=max_change,
        near_absolute_tolerance=near_atol,
        assembly_seconds=time.perf_counter() - start,
        operator_mb=d.nbytes / 1e6,
        max_self_trace_error=float(
            np.max(abs(np.trace(diagonal, axis1=1, axis2=2) + 1))
        ),
        max_trace_identity_error=float(np.max(abs(traces + np.eye(n)))),
    )


def solve_magnetization(
    cells,
    chi,
    background_nT,
    remanence=(0, 0, 0),
    demag=True,
    operator=None,
    order=10,
    rtol=1e-10,
    maxiter=200,
):
    """SOLVE_MAGNETIZATION solves the linear material equation.

    Notes:
        (I - X D) M = X H0 + Mr is solved by block-preconditioned GMRES.
        Susceptibility and remanence are prescribed; hysteresis and saturation
        are excluded. A small residual verifies the discrete solve, not accuracy.
    Input:
        cells          (ncell, 8, 3) or (ncell, 27, 3) geometry, m.
        chi            Scalar, (ncell,), (3, 3) or (ncell, 3, 3), SI.
        background_nT  (3,) or (ncell, 3) background induction, nT.
        remanence      (3,) or (ncell, 3), A/m; default zero.
        demag          Include magnetic interactions; default True.
        operator       Optional D assembled for exactly these cells and ordering.
        order          Base face order when constructing D; default 10.
        rtol           Relative GMRES tolerance in (0, 1); default 1e-10.
        maxiter        Positive GMRES restart-cycle limit; default 200.
    Output:
        (M, info): M is (ncell, 3), A/m. info contains convergence status,
        residual history, iteration count and available timing information.
        With demag=False, M = chi H0 + Mr without solving an interaction system.
    Update records:
        Tao Chen    05-Dec-2026    Documented material law and solver contract.
    See also: susceptibility, demag_operator, magnetics.
    """
    degree_of(cells)
    n = len(cells)
    if n == 0:
        raise ValueError("At least one magnetic cell is required")
    if not np.isfinite(rtol) or rtol <= 0 or rtol >= 1:
        raise ValueError(
            "Relative solver tolerance must be finite and between zero and one"
        )
    if (
        isinstance(maxiter, (bool, np.bool_))
        or not isinstance(maxiter, (int, np.integer))
        or maxiter < 1
    ):
        raise ValueError("Maximum iteration count must be a positive integer")
    c = tensors(chi, n)
    h0 = np.broadcast_to(np.asarray(background_nT, float), (n, 3)) * 1e-9 / MU0
    mr = np.broadcast_to(np.asarray(remanence, float), (n, 3)).copy()
    if not np.all(np.isfinite(h0)) or not np.all(np.isfinite(mr)):
        raise ValueError("Non-finite magnetic inputs")
    rhs = np.einsum("nij,nj->ni", c, h0) + mr
    if not demag:
        return rhs, dict(
            demag=False, iterations=0, relative_residual=0.0, converged=True
        )
    if operator is None:
        d, assembly = demag_operator(cells, order)
    else:
        d = np.asarray(operator, float)
        assembly = {}
        if d.shape != (3 * n, 3 * n) or not np.all(np.isfinite(d)):
            raise ValueError("Invalid demagnetization operator")

    def mv(v):
        return (
            v.reshape(n, 3) - np.einsum("nij,nj->ni", c, (d @ v).reshape(n, 3))
        ).ravel()

    a = LinearOperator((3 * n, 3 * n), matvec=mv, dtype=float)
    blocks = np.array(
        [np.eye(3) - c[k] @ d[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] for k in range(n)]
    )
    inv = np.linalg.inv(blocks)
    pre = LinearOperator(
        a.shape,
        matvec=lambda v: np.einsum("nij,nj->ni", inv, v.reshape(n, 3)).ravel(),
        dtype=float,
    )
    history = []
    start = time.perf_counter()
    x, info = gmres(
        a,
        rhs.ravel(),
        M=pre,
        rtol=rtol,
        atol=0.0,
        restart=min(60, 3 * n),
        maxiter=maxiter,
        callback=history.append,
        callback_type="pr_norm",
    )
    relative = np.linalg.norm(mv(x) - rhs.ravel()) / max(np.linalg.norm(rhs), 1e-30)
    if info != 0 or relative > max(5 * rtol, 1e-12):
        raise RuntimeError(
            f"Magnetization not converged: GMRES info={info}, residual={relative}"
        )
    return x.reshape(n, 3), dict(
        demag=True,
        iterations=len(history),
        relative_residual=float(relative),
        converged=True,
        solve_seconds=time.perf_counter() - start,
        residual_history=[float(v) for v in history],
        **assembly,
    )
