"""Independent ellipsoidal and polyhedral magnetic reference solutions.

Ellipsoid integrals use a one-dimensional adaptive Dirichlet integral, with
analytic derivatives of its moving lower limit. Polyhedron derivatives use
edge logarithms and face solid angles. Neither uses hexahedral quadrature.

Independent ellipsoidal and polyhedral reference calculations. The magnetic gradient uses analytic kernel derivatives, not the production hex quadrature.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from .forward import MU0
from .kernels import G


def ellipsoid_demag(axes, rotation=None):
    """Integrate independent ellipsoid demagnetizing factors and rotate the (3, 3) tensor."""
    a = np.asarray(axes, float) / max(axes)
    if a.shape != (3,) or np.min(a) <= 0:
        raise ValueError("Three positive semi-axes required")
    vals, err = quad_vec(
        lambda s: 1 / ((a * a + s) * np.sqrt(np.prod(a * a + s))),
        0,
        np.inf,
        epsabs=2e-12,
        epsrel=2e-12,
    )
    if err > 1e-9:
        raise RuntimeError("Demagnetizing factors did not converge")
    n = np.prod(a) * vals / 2
    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    return rot @ np.diag(n) @ rot.T


def ellipsoid_magnetization(axes, rotation, chi, background_nT, remanence=(0, 0, 0)):
    """Return uniform analytic M (A/m) and shape tensor N for a linear magnetic ellipsoid."""
    c = np.asarray(chi, float)
    if c.ndim == 0:
        c = c * np.eye(3)
    n = ellipsoid_demag(axes, rotation)
    m = np.linalg.solve(
        np.eye(3) + c @ n, c @ (np.asarray(background_nT) * 1e-9 / MU0) + remanence
    )
    return m, n


def ellipsoid_magnetics(obs, centre, axes, magnetization, rotation=None):
    """Calculate exterior phi (A), B (nT) and its gradient (nT/m) from independent 1-D ellipsoid integrals."""
    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    length = max(axes)
    a = np.asarray(axes) / length
    a2 = a * a
    local = (np.asarray(obs) - centre) @ rot / length
    m = rot.T @ np.asarray(magnetization)
    values = []
    coef = -2 * np.pi * np.prod(a)
    for x in local:
        if np.sum(x * x / a2) <= 1:
            raise ValueError("Exterior reference only")
        lam = brentq(
            lambda s: np.sum(x * x / (a2 + s)) - 1, 0, float(x @ x), xtol=1e-13
        )
        integ, err = quad_vec(
            lambda s: 1 / ((a2 + s) * np.sqrt(np.prod(a2 + s))),
            lam,
            np.inf,
            epsabs=2e-12,
            epsrel=2e-12,
        )
        if err > 1e-9:
            raise RuntimeError("Exterior ellipsoid integrals did not converge")
        d = a2 + lam
        delta = np.sqrt(np.prod(d))
        v = x / d
        s = np.sum(v * v)
        lk = 2 * v / s
        grad = coef * length * x * integ
        hess = coef * (np.diag(integ) - 2 * np.outer(v, v) / (delta * s))
        third = np.empty((3, 3, 3))
        aa = 1 / (delta * s)
        for k in range(3):
            dv = -x / d**2 * lk[k]
            dv[k] += 1 / d[k]
            ds = 2 * x[k] / d[k] ** 2 - 2 * np.sum(x * x / d**3) * lk[k]
            da = -aa * (0.5 * np.sum(1 / d) * lk[k] + ds / s)
            third[:, :, k] = (
                coef
                * (
                    -np.diag(1 / (d * delta)) * lk[k]
                    - 2 * (np.outer(dv, v) + np.outer(v, dv)) * aa
                    - 2 * np.outer(v, v) * da
                )
                / length
            )
        values.append(
            (
                -grad @ m / (4 * np.pi),
                100 * rot @ (hess @ m),
                100 * rot @ np.einsum("ijk,j->ik", third, m) @ rot.T,
            )
        )
    return dict(
        potential_A=np.array([v[0] for v in values]),
        field_nT=np.array([v[1] for v in values]),
        gradient_nT_m=np.array([v[2] for v in values]),
    )


def polyhedron_magnetics(poly, obs, magnetization):
    """Constant M exterior reference, analytic through magnetic gradients."""
    o = np.atleast_2d(np.asarray(obs))
    m = np.asarray(magnetization)
    grav = poly.gravity(o, 1.0)
    potential = -(grav["gravity_mGal"] / (G * 1e5)) @ m / (4 * np.pi)
    field = 100 * np.einsum("oij,j->oi", grav["gradient_E"] / (G * 1e9), m)
    gradients = []
    for point in o:
        r = poly.vertices - point
        dist = np.linalg.norm(r, axis=1)
        a, b, c = [r[poly.faces[:, i]] for i in range(3)]
        na, nb, nc = [dist[poly.faces[:, i]] for i in range(3)]
        numerator = np.sum(a * np.cross(b, c), axis=1)
        denom = (
            na * nb * nc
            + na * np.sum(b * c, axis=1)
            + nb * np.sum(c * a, axis=1)
            + nc * np.sum(a * b, axis=1)
        )
        dn = -(np.cross(b, c) + np.cross(c, a) + np.cross(a, b))
        dd = -(
            a / na[:, None] * (nb * nc + np.sum(b * c, axis=1))[:, None]
            + b / nb[:, None] * (nc * na + np.sum(c * a, axis=1))[:, None]
            + c / nc[:, None] * (na * nb + np.sum(a * b, axis=1))[:, None]
            + na[:, None] * (b + c)
            + nb[:, None] * (c + a)
            + nc[:, None] * (a + b)
        )
        domega = (
            2
            * (denom[:, None] * dn - numerator[:, None] * dd)
            / (denom**2 + numerator**2)[:, None]
        )
        en = poly.edge_nodes
        total = dist[en].sum(axis=1)
        length = poly.edge_length
        dlog = (
            2
            * length[:, None]
            * np.sum(r[en] / dist[en, None], axis=1)
            / (total**2 - length**2)[:, None]
        )
        third = np.einsum("eij,ek->ijk", poly.edge_dyad, dlog) - np.einsum(
            "fij,fk->ijk", poly.face_dyad, domega
        )
        gradients.append(100 * np.einsum("ijk,j->ik", third, m))
    return dict(
        potential_A=potential, field_nT=field, gradient_nT_m=np.array(gradients)
    )
