"""Potential-field kernels. SI coordinates, density kg/m3, susceptibility SI.

Gravity is mGal; gravity gradients are Eotvos; magnetic anomalies are nT.
Axes: x and y horizontal, z down. T_ij = partial g_i / partial observation x_j.
Receivers must be outside source cells for gradients and magnetic fields.

Legacy Q1 helpers retained for the original benchmarks. The tmi kernel is the linear projection for induced magnetization; use forward.total_field for the exact vector-magnitude anomaly.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import LinearOperator

G = 6.67430e-11


def polygon_gz(observations, cells):
    """Exact polygon boundary integral, equivalent to thesis eq. 3-9.

    Positive (x,z) signed orientation required. Straight-edge logarithm integral
    avoids atan(z/x) quadrant and vertical-edge divisions in the printed formula.
    """
    obs, cells = np.asarray(observations), np.asarray(cells)
    b = np.roll(cells, -1, axis=1)
    d = b - cells
    length = np.linalg.norm(d, axis=-1)
    if np.any(length <= 0):
        raise ValueError("Zero length edge")
    tangent = d / length[..., None]
    a = cells[None] - obs[:, None, None, :]
    s0 = np.sum(a * tangent, axis=-1)
    s1 = s0 + length
    h = abs(a[..., 0] * tangent[..., 1] - a[..., 1] * tangent[..., 0])

    def primitive(s):
        radius2 = s * s + h * h
        return (
            s * np.log(np.maximum(radius2, np.finfo(float).tiny))
            - 2 * s
            + 2 * h * np.arctan2(s, h)
        )

    integral = primitive(s1) - primitive(s0)
    return -G * 1e5 * np.sum(tangent[..., 0] * integral, axis=-1)


def quadrature(cells, order=4):
    """Q1 isoparametric mapping with positive Jacobian; supports quads and hexes."""
    cells = np.asarray(cells)
    dim = cells.shape[-1]
    signs = (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        if dim == 2
        else np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
    )
    p, w = leggauss(order)
    grid = list(itertools.product(range(order), repeat=dim))
    points = np.array([[p[i] for i in row] for row in grid])
    weights = np.array([np.prod([w[i] for i in row]) for row in grid])
    terms = (1 + points[:, None, :] * signs[None]) / 2
    basis = np.prod(terms, axis=-1)
    deriv = np.stack(
        [
            np.prod(np.delete(terms, k, axis=-1), axis=-1) * signs[None, :, k] / 2
            for k in range(dim)
        ],
        axis=-1,
    )
    coordinates = np.einsum("qv,cvd->cqd", basis, cells)
    jacobian = np.einsum("qvk,cvd->cqdk", deriv, cells)
    det = np.linalg.det(jacobian)
    if np.any(det <= 0):
        raise ValueError("Nonpositive Q1 Jacobian")
    return coordinates, det * weights[None]


def kernel_blocks(
    obs,
    sources,
    weights,
    components=("gz",),
    field=(0.5, 0, 0.866025403784),
    b0_nt=50000.0,
    chunk=16,
):
    """Yield blocks (component, start, sensitivity), without allocating full kernel."""
    obs = np.asarray(obs)
    dim = obs.shape[1]
    f = np.asarray(field, float)
    f = f / np.linalg.norm(f)
    valid = (
        {"gx", "gz", "gxx", "gxz", "gzz"}
        if dim == 2
        else {
            "potential",
            "gx",
            "gy",
            "gz",
            "gxx",
            "gxy",
            "gxz",
            "gyy",
            "gyz",
            "gzz",
            "tmi",
        }
    )
    if set(components) - valid:
        raise ValueError(f"Unsupported components: {set(components)-valid}")
    index = {"x": 0, "y": 1, "z": dim - 1}
    for start in range(0, len(obs), chunk):
        r = sources[None] - obs[start : start + chunk, None, None, :]
        r2 = np.sum(r * r, axis=-1)
        if np.any(r2 == 0):
            raise ValueError("Receiver on a quadrature source")
        for comp in components:
            if comp == "potential":
                value = G / np.sqrt(r2)  # m2/s2 per kg/m3; U positive, g = grad U
            elif comp == "tmi":
                rf = np.einsum("ocqd,d->ocq", r, f)
                value = b0_nt / (4 * np.pi) * (3 * rf * rf / r2**2.5 - 1 / r2**1.5)
            elif len(comp) == 2:
                i = index[comp[1]]
                value = (
                    2 * G * r[..., i] / r2 if dim == 2 else G * r[..., i] / r2**1.5
                ) * 1e5
            else:
                i, j = index[comp[1]], index[comp[2]]
                value = (
                    (2 * G * (2 * r[..., i] * r[..., j] / r2**2 - (i == j) / r2))
                    if dim == 2
                    else G * (3 * r[..., i] * r[..., j] / r2**2.5 - (i == j) / r2**1.5)
                ) * 1e9
            yield comp, start, np.sum(value * weights[None], axis=-1)


def matrices(obs, cells, components=("gz",), order=4, **kwargs):
    q, w = quadrature(cells, order)
    result = {c: np.empty((len(obs), len(cells))) for c in components}
    for c, start, block in kernel_blocks(obs, q, w, components, **kwargs):
        result[c][start : start + len(block)] = block
    return result


def matrix_free(obs, cells, components=("gz",), order=4, **kwargs):
    """Exact discrete transpose shares quadrature with matvec; source cache only."""
    q, w = quadrature(cells, order)
    nobs, nmodel = len(obs), len(cells)
    positions = {c: i for i, c in enumerate(components)}

    def mv(model):
        out = np.zeros((len(components), nobs))
        for c, start, b in kernel_blocks(obs, q, w, components, **kwargs):
            out[positions[c], start : start + len(b)] = b @ model
        return out.ravel()

    def rmv(data):
        data = np.asarray(data).reshape(len(components), nobs)
        out = np.zeros(nmodel)
        for c, start, b in kernel_blocks(obs, q, w, components, **kwargs):
            out += b.T @ data[positions[c], start : start + len(b)]
        return out

    return LinearOperator(
        (len(components) * nobs, nmodel), matvec=mv, rmatvec=rmv, dtype=float
    )


def adaptive_matrices(
    obs,
    cells,
    components,
    atol,
    orders=(2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96),
    **kwargs,
):
    """Component-aware quadrature prototype with two successive convergence checks.

    atol is in output units PER UNIT SI PROPERTY (kg/m3 or SI susceptibility).
    Orders are selected for each receiver-cell pair. A difference estimator is
    not a rigorous bound; validate near-field outputs independently. This clear
    reference implementation prioritizes correctness, not large-scale speed.
    """
    output = {c: np.zeros((len(obs), len(cells))) for c in components}
    selected = np.zeros((len(obs), len(cells)), int)
    evaluation_points = 0
    for j, cell in enumerate(cells):
        for i, point in enumerate(obs):
            previous = None
            stable = 0
            for order in orders:
                current = matrices(
                    np.asarray([point]), np.asarray([cell]), components, order, **kwargs
                )
                evaluation_points += order ** cell.shape[-1]
                if previous is not None:
                    okay = all(
                        abs(current[c][0, 0] - previous[c][0, 0]) <= atol[c]
                        for c in components
                    )
                    stable = stable + 1 if okay else 0
                if stable >= 2:
                    break
                previous = current
            if stable < 2:
                raise RuntimeError(
                    f"Quadrature tolerance not met at observation {i}, cell {j}; increase orders"
                )
            selected[i, j] = order
            for c in components:
                output[c][i, j] = current[c][0, 0]
    return output, dict(
        orders=selected.tolist(), total_evaluated_points=evaluation_points
    )


def prism_gz(obs, bounds):
    """Independent analytic rectangular prism check, thesis eq. 3-12.

    bounds is ((xmin,xmax),(ymin,ymax),(zmin,zmax)); exterior observations only.
    atan of the ratio (not quadrant atan2) is required in this primitive.
    """
    obs = np.asarray(obs)
    out = np.zeros(len(obs))
    for i, j, k in itertools.product(range(2), repeat=3):
        x, y, z = (np.asarray([bounds[0][i], bounds[1][j], bounds[2][k]]) - obs).T
        radius = np.sqrt(x * x + y * y + z * z)
        with np.errstate(divide="ignore", invalid="ignore"):
            primitive = (
                x * np.log(y + radius)
                + y * np.log(x + radius)
                - z * np.arctan(x * y / (z * radius))
            )
        if not np.all(np.isfinite(primitive)):
            raise ValueError("Analytic reference excludes degenerate alignment")
        out -= (-1) ** (3 - i - j - k) * primitive
    return G * 1e5 * out
