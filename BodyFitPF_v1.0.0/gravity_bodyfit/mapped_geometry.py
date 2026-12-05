"""Q1/Q2 hexahedral geometry for volume and surface integral operators.

Q2 nodes follow itertools.product((-1,0,1), repeat=3). Material properties
remain cellwise constant. Positivity checks are sampled, not a proof of global
injectivity; the caller must supply a nonoverlapping conforming mesh.

Common Q1/Q2 geometry for volume and surface quadrature. Mapping degree and Gaussian order are independent controls.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

from functools import lru_cache
import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from .forward_mesh import shape, mesh_quality, check_exterior

Q2_POINTS = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)))


def degree_of(cells):
    """Validate finite geometry shape and return degree 1 for 8 nodes or 2 for 27 nodes."""
    c = np.asarray(cells, float)
    if (
        c.ndim != 3
        or c.shape[-1] != 3
        or c.shape[1] not in (8, 27)
        or not np.all(np.isfinite(c))
    ):
        raise ValueError("Finite (ncell,8,3) or (ncell,27,3) geometry required")
    return 1 if c.shape[1] == 8 else 2


def basis(points, degree):
    """Evaluate Q1/Q2 tensor-product shape functions and reference derivatives.

    points has shape (npoint, 3); the reference domain is [-1, 1]^3.
    Returns basis (npoint, nnode) and derivatives (npoint, nnode, 3).
    Q1 follows SIGNS; Q2 follows Q2_POINTS, with its last index varying fastest.
    """
    if degree == 1:
        return shape(points)
    if degree != 2:
        raise ValueError("Only Q1 or Q2 supported")
    x = np.atleast_2d(points)
    b1 = np.stack([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2], axis=-1)
    d1 = np.stack([x - 0.5, -2 * x, x + 0.5], axis=-1)
    idx = (Q2_POINTS + 1).astype(int)
    terms = np.stack([b1[:, i, idx[:, i]] for i in range(3)], axis=-1)
    b = np.prod(terms, axis=-1)
    d = np.stack(
        [
            d1[:, i, idx[:, i]] * np.prod(np.delete(terms, i, axis=-1), axis=-1)
            for i in range(3)
        ],
        axis=-1,
    )
    return b, d


@lru_cache(maxsize=32)
def _volume_rule(degree, order):
    """Cache reference basis values, derivatives and tensor-product Gaussian weights."""
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Positive integer order required")
    p, w = leggauss(order)
    ii = np.array(list(itertools.product(range(order), repeat=3)))
    b, d = basis(p[ii], degree)
    return b, d, np.prod(w[ii], axis=1)


def mapped_quadrature(cells, degree, order):
    """Return physical source points (m) and volume weights (m^3).

    cells is (ncell, nnode, 3); degree is 1 or 2 and order is the
    number of Gaussian points per axis. Outputs have shapes
    (ncell, order^3, 3) and (ncell, order^3). Nonpositive sampled
    integration Jacobians are rejected; global mesh validity is not proved.
    """
    b, d, w = _volume_rule(degree, order)
    q = np.einsum("qv,cvd->cqd", b, cells)
    jac = np.einsum("qvk,cvd->cqdk", d, cells)
    det = np.linalg.det(jac)
    if np.any(det <= 0):
        raise ValueError("Nonpositive integration Jacobian")
    return q, det * w[None]


@lru_cache(maxsize=24)
def _surface_rule(degree, order):
    """Cache oriented face basis values; Q2 faces use their nine active nodes."""
    p, w = leggauss(order)
    ii = np.array(list(itertools.product(range(order), repeat=2)))
    uv = p[ii]
    if degree == 1:
        from .forward_mesh import FACES

        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        t = (1 + uv[:, None, :] * signs) / 2
        return (
            np.prod(t, axis=-1),
            signs[None, :, 0] / 2 * t[:, :, 1],
            signs[None, :, 1] / 2 * t[:, :, 0],
            np.prod(w[ii], axis=1),
            FACES,
            np.ones(6),
        )
    # Only the nine nodes on a Q2 face affect its coordinates and tangents.
    idx = np.array(list(itertools.product(range(3), repeat=2)))
    v = np.stack([uv * (uv - 1) / 2, 1 - uv * uv, uv * (uv + 1) / 2], axis=-1)
    d = np.stack([uv - 0.5, -2 * uv, uv + 0.5], axis=-1)
    b = v[:, 0, idx[:, 0]] * v[:, 1, idx[:, 1]]
    du = d[:, 0, idx[:, 0]] * v[:, 1, idx[:, 1]]
    dv = v[:, 0, idx[:, 0]] * d[:, 1, idx[:, 1]]
    faces = []
    orient = []
    for k in range(3):
        a, bb = (k + 1) % 3, (k + 2) % 3
        for sign in (-1, 1):
            nodes = np.zeros((9, 3))
            nodes[:, k] = sign
            nodes[:, a] = idx[:, 0] - 1
            nodes[:, bb] = idx[:, 1] - 1
            faces.append(
                [np.where(np.all(Q2_POINTS == node, axis=1))[0][0] for node in nodes]
            )
            orient.append(sign)
    return b, du, dv, np.prod(w[ii], axis=1), np.array(faces), np.array(orient)


def mapped_surface_quadrature(cells, order=8):
    """Map all six faces to points and weighted outward area vectors.

    Input cells has shape (ncell, 8 or 27, 3), in m. Outputs are both
    (ncell, 6*order^2, 3), with units m and m^2, respectively.
    The area vector includes the face Jacobian, quadrature weight and orientation;
    do not multiply by another surface weight in the demagnetization operator.
    """
    degree = degree_of(cells)
    b, du, dv, w, indices, orient = _surface_rule(degree, order)
    faces = np.asarray(cells)[:, indices]
    q = np.einsum("qv,cfvd->cfqd", b, faces)
    u = np.einsum("qv,cfvd->cfqd", du, faces)
    v = np.einsum("qv,cfvd->cfqd", dv, faces)
    area = np.cross(u, v) * w[None, None, :, None] * orient[None, :, None, None]
    return q.reshape(len(cells), -1, 3), area.reshape(len(cells), -1, 3)


def mapped_centres(cells):
    """Return physical mapped reference centers, shape (ncell, 3), in m."""
    b, _ = basis(np.zeros((1, 3)), degree_of(cells))
    return np.einsum("qv,cvd->cqd", b, cells)[:, 0]


def mapped_quality(cells, degree=None):
    """Sample the Jacobian and return volume and distortion diagnostics.

    Geometry is checked at 5^3 reference positions and volume quadrature nodes.
    Positive samples do not prove injectivity or exclude intercell overlap.
    """
    degree = degree_of(cells) if degree is None else degree
    pts = np.array(list(itertools.product(np.linspace(-1, 1, 5), repeat=3)))
    _, d = basis(pts, degree)
    jj = np.einsum("qvk,cvd->cqdk", d, cells)
    det = np.linalg.det(jj)
    scaled = det / np.prod(np.linalg.norm(jj, axis=-2), axis=-1)
    if det.min() <= 0:
        raise ValueError("Nonpositive sampled geometry Jacobian")
    sv = np.linalg.svd(jj, compute_uv=False)
    _, w = mapped_quadrature(cells, degree, 4)
    return dict(
        cells=len(cells),
        geometry_degree=degree,
        volume_m3=float(w.sum()),
        min_sampled_scaled_jacobian=float(scaled.min()),
        max_sampled_jacobian_condition=float((sv[..., 0] / sv[..., -1]).max()),
        validity_check="5^3 points plus all quadrature nodes; not global injectivity proof",
    )


def check_mapped_exterior(obs, cells):
    """Conservative bounding boxes and inverse mapping; ambiguous points fail.

    Q2 boxes use tensor Bernstein control points, not just the nodal bounds.
    Any failed inverse-map classification within a candidate box is rejected.
    """
    degree = degree_of(cells)
    if degree == 1:
        return check_exterior(obs, cells)
    control = np.array(cells).reshape(-1, 3, 3, 3, 3).copy()
    for axis in (1, 2, 3):
        sl = [slice(None)] * 5
        sl[axis] = 1
        control[tuple(sl)] = 2 * np.take(control, 1, axis=axis) - 0.5 * (
            np.take(control, 0, axis=axis) + np.take(control, 2, axis=axis)
        )
    control = control.reshape(-1, 27, 3)
    low = control.min(axis=1)
    high = control.max(axis=1)
    for point in np.asarray(obs):
        candidates = np.where(np.all((point >= low) & (point <= high), axis=1))[0]
        for k in candidates:
            xi = np.zeros(3)
            scale = max(np.linalg.norm(high[k] - low[k]), 1.0)
            converged = False
            for _ in range(30):
                b, d = basis(xi[None], 2)
                res = b[0] @ cells[k] - point
                if np.linalg.norm(res) < 1e-10 * scale:
                    converged = True
                    break
                try:
                    step = np.linalg.solve(cells[k].T @ d[0], res)
                except np.linalg.LinAlgError:
                    break
                xi -= step
                if np.max(abs(xi)) > 10:
                    break
            if not converged:
                raise ValueError(
                    "Ambiguous Q2 exterior classification; inverse map failed"
                )
            if np.max(abs(xi)) <= 1 + 1e-9:
                raise ValueError("Receiver is inside/on an active Q2 cell")
