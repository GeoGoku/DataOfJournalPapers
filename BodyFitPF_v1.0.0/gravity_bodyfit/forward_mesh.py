"""Q1 geometry for forward experiments, metres in a right-handed x,y,z-down frame.

Eight-node hexes have bilinear faces. Curved geological surfaces are approximated
by these faces; increasing integration order does NOT remove geometry error.

Q1 mesh construction and validation. Node ordering and face orientation are shared by volume and surface integration.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from .kernels import quadrature

SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    float,
)
FACES = np.array(
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
)


def shape(points):
    """Evaluate eight-node Q1 basis values and derivatives in the SIGNS node order."""
    p = np.atleast_2d(points)
    t = (1 + p[:, None, :] * SIGNS) / 2
    b = np.prod(t, axis=-1)
    d = np.stack(
        [
            np.prod(np.delete(t, k, axis=-1), axis=-1) * SIGNS[:, k] / 2
            for k in range(3)
        ],
        axis=-1,
    )
    return b, d


def cells_from_nodes(nodes):
    """Extract Q1 cells from a structured (nz, ny, nx, 3) physical node array."""
    return np.stack(
        [
            nodes[:-1, :-1, :-1],
            nodes[:-1, :-1, 1:],
            nodes[:-1, 1:, 1:],
            nodes[:-1, 1:, :-1],
            nodes[1:, :-1, :-1],
            nodes[1:, :-1, 1:],
            nodes[1:, 1:, 1:],
            nodes[1:, 1:, :-1],
        ],
        axis=-2,
    ).reshape(-1, 8, 3)


def mesh_quality(cells):
    """Check sampled Q1 Jacobians and return volume and scaled-Jacobian diagnostics."""
    c = np.asarray(cells, float)
    if c.ndim != 3 or c.shape[1:] != (8, 3) or not np.all(np.isfinite(c)):
        raise ValueError("Expected finite (ncell,8,3) hexahedral vertices")
    p = np.array(list(itertools.product(np.linspace(-1, 1, 5), repeat=3)))
    _, d = shape(p)
    j = np.einsum("qvk,cvd->cqdk", d, c)
    det = np.linalg.det(j)
    scaled = det / np.prod(np.linalg.norm(j, axis=-2), axis=-1)
    if np.any(det <= 0) or not np.all(np.isfinite(scaled)):
        raise ValueError("Nonpositive or degenerate sampled Q1 Jacobian")
    _, w = quadrature(c, 3)
    return dict(
        cells=len(c),
        min_sampled_jacobian_m3=float(det.min()),
        min_sampled_scaled_jacobian=float(scaled.min()),
        volume_m3=float(w.sum()),
        validity_check="5x5x5 samples per cell; not a global injectivity proof",
    )


def check_exterior(obs, cells):
    """Reject receivers inside/on source cells by inverse Q1 mapping.

    The public all-component forward API is exterior-only. Source-free boreholes
    are allowed if the model explicitly leaves a void. Cell interiors need the
    contact terms of the second derivative and are not silently approximated.
    """
    lo, hi = cells.min(axis=1), cells.max(axis=1)
    eps = max(float(np.ptp(cells, axis=(0, 1)).max()) * 1e-10, 1e-10)
    for p in obs:
        candidates = np.where(
            np.all(p >= lo - eps, axis=1) & np.all(p <= hi + eps, axis=1)
        )[0]
        for k in candidates:
            xi = np.zeros(3)
            for _ in range(30):
                b, d = shape(xi)
                residual = b[0] @ cells[k] - p
                if np.linalg.norm(residual) < eps:
                    break
                jac = cells[k].T @ d[0]
                try:
                    xi -= np.linalg.solve(jac, residual)
                except np.linalg.LinAlgError:
                    raise ValueError(
                        "Cannot classify receiver relative to cell"
                    ) from None
                if np.linalg.norm(xi) > 100:
                    break
            b, _ = shape(xi)
            if (
                np.linalg.norm(b[0] @ cells[k] - p) < eps
                and np.max(abs(xi)) <= 1 + 1e-9
            ):
                raise ValueError(
                    "Receiver is inside/on an active cell; exterior API only"
                )
            if np.linalg.norm(b[0] @ cells[k] - p) >= eps:
                raise ValueError("Inverse-map receiver classification did not converge")


def split_hex(cell):
    """Exact restriction of a trilinear map to its eight reference subcubes."""
    centres = SIGNS * 0.5
    b, _ = shape((centres[:, None, :] + SIGNS[None] * 0.5).reshape(-1, 3))
    return (b @ cell).reshape(8, 8, 3)


def surface_quadrature(cells, order=8):
    """Coordinates and outward vector-area weights on all six bilinear faces."""
    p, w = leggauss(order)
    ii = np.array(list(itertools.product(range(order), repeat=2)))
    uv = p[ii]
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    t = (1 + uv[:, None, :] * signs) / 2
    b = np.prod(t, axis=-1)
    du = signs[None, :, 0] / 2 * t[:, :, 1]
    dv = signs[None, :, 1] / 2 * t[:, :, 0]
    faces = np.asarray(cells)[:, FACES]
    q = np.einsum("qv,cfvd->cfqd", b, faces)
    area = np.cross(
        np.einsum("qv,cfvd->cfqd", du, faces), np.einsum("qv,cfvd->cfqd", dv, faces)
    )
    area *= np.prod(w[ii], axis=-1)[None, None, :, None]
    return q.reshape(len(cells), -1, 3), area.reshape(len(cells), -1, 3)


def sphere_mesh(n, radius=100.0, centre=(0, 0, 200), axes=(1, 1, 1), rotation=None):
    """Nonsingular Q1 mesh obtained from a spherified cube, n^3 cells.

    It approximates, rather than exactly represents, a sphere/ellipsoid boundary.
    """
    w, v, u = np.meshgrid(*[np.linspace(-1, 1, n + 1)] * 3, indexing="ij")
    x = u * np.sqrt(1 - v * v / 2 - w * w / 2 + v * v * w * w / 3)
    y = v * np.sqrt(1 - w * w / 2 - u * u / 2 + w * w * u * u / 3)
    z = w * np.sqrt(1 - u * u / 2 - v * v / 2 + u * u * v * v / 3)
    nodes = np.stack([x, y, z], axis=-1) * np.asarray(axes) * radius
    if rotation is not None:
        nodes = nodes @ np.asarray(rotation).T
    nodes += np.asarray(centre)
    return nodes, cells_from_nodes(nodes)


def dual_complex_mesh(n=10):
    """Terrain plus folded layers and a laterally bounded, warped buried lens.

    Three conforming vertical blocks. Region ids: 0 overburden, 1 host,
    2 dense/magnetic lens, 3 basement. All interfaces are shared mesh faces.
    """
    if n < 4:
        raise ValueError("At least four lateral intervals required")
    k = n // 4

    def axis(a, b):
        return np.r_[
            np.linspace(-400, a, k + 1)[:-1],
            np.linspace(a, b, n - 2 * k + 1)[:-1],
            np.linspace(b, 400, k + 1),
        ]

    x = axis(-200, 200)
    y = axis(-160, 160)
    yy, xx = np.meshgrid(y, x, indexing="ij")

    def surface(x, y):
        return -65 * np.exp(-((x + 80) ** 2 + (y - 40) ** 2) / 190**2) + 18 * np.sin(
            x / 150
        ) * np.cos(y / 170)

    top = surface(xx, yy)
    upper = 100 + 32 * np.sin(xx / 180) * np.cos(yy / 210) + 0.05 * xx
    lower = upper + 55 + 15 * np.cos(xx / 160 + yy / 190)
    horizons = [top, upper, lower, np.full_like(top, 420.0)]
    counts = [3, 2, 3]
    layers = []
    blocks = []
    for ib, (a, b, k) in enumerate(zip(horizons[:-1], horizons[1:], counts)):
        for j in range(k):
            layers.append(a + (b - a) * j / k)
            blocks.append(ib)
    layers.append(horizons[-1])
    zz = np.array(layers)
    xx = np.broadcast_to(xx, zz.shape).copy()
    yy = np.broadcast_to(yy, zz.shape).copy()
    depth = (zz - np.broadcast_to(top, zz.shape)) / (420 - top)
    shift = (
        np.sin(np.pi * depth)
        * np.sin(np.pi * (xx + 400) / 800)
        * np.sin(np.pi * (yy + 400) / 800)
    )
    xx += 35 * shift * np.cos(yy / 200)
    yy += 22 * shift * np.sin(xx / 230)
    nodes = np.stack([xx, yy, zz], axis=-1)
    cellblock = np.broadcast_to(np.array(blocks)[:, None, None], (8, n, n))
    u = (x[:-1] + x[1:]) / 2
    v = (y[:-1] + y[1:]) / 2
    vv, uu = np.meshgrid(v, u, indexing="ij")
    footprint = (abs(uu) < 200) & (abs(vv) < 160)
    region = np.where(cellblock == 0, 0, np.where(cellblock == 2, 3, 1))
    region[(cellblock == 1) & np.broadcast_to(footprint, region.shape)] = 2
    return nodes, cells_from_nodes(nodes), region.ravel(), surface
