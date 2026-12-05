"""Independent closed-form uniform-polyhedron gravity (Werner & Scheeres 1996).

https://doi.org/10.1007/BF00053511
Outward oriented triangular, closed, non-self-intersecting surfaces required.
Concave bodies are allowed. Connectivity/orientation/volume are checked here;
self-intersection is NOT checked. Receivers on edges/vertices are excluded.
Units/convention: metres, kg/m3; U positive, g=grad U, T=Hessian U.
This reference uses edge logarithms and face solid angles, no volume quadrature.

Closed-form polyhedral and prism references, plus one-dimensional ellipsoid integrals. These references have different geometric assumptions from curved hexahedra.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import numpy as np
from .kernels import G


class Polyhedron:
    def __init__(self, vertices, faces):
        v = np.asarray(vertices, float)
        f = np.asarray(faces, int)
        if v.ndim != 2 or v.shape[1] != 3 or not np.all(np.isfinite(v)):
            raise ValueError("Finite vertices (n,3) required")
        if f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
            raise ValueError("Triangle indices required")
        tri = v[f]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area2 = np.linalg.norm(normal, axis=1)
        if np.any(area2 <= 0):
            raise ValueError("Degenerate triangle")
        normal /= area2[:, None]
        edges = {}
        for k, face in enumerate(f):
            for a, b in zip(face, np.roll(face, -1)):
                key = tuple(sorted((a, b)))
                e = (v[b] - v[a]) / np.linalg.norm(v[b] - v[a])
                entry = edges.setdefault(key, [])
                entry.append((a, b, np.outer(normal[k], np.cross(e, normal[k]))))
        for entries in edges.values():
            if len(entries) != 2 or entries[0][:2] != entries[1][:2][::-1]:
                raise ValueError(
                    "Surface is not a closed consistently oriented manifold"
                )
        centre = v.mean(axis=0)
        t = tri - centre
        vol = np.einsum("fi,fi->f", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
        if vol <= 0:
            raise ValueError("Outward orientation and positive signed volume required")
        self.vertices, self.faces, self.volume = v, f, float(vol)
        self.face_dyad = normal[:, :, None] * normal[:, None, :]
        self.edge_nodes = np.array(list(edges))
        self.edge_dyad = np.array(
            [sum(e[2] for e in entries) for entries in edges.values()]
        )
        if np.max(abs(self.edge_dyad - self.edge_dyad.transpose(0, 2, 1))) > 1e-12:
            raise ValueError("Inconsistent edge dyads")
        self.edge_length = np.linalg.norm(
            v[self.edge_nodes[:, 1]] - v[self.edge_nodes[:, 0]], axis=1
        )

    def gravity(self, obs, density):
        o = np.atleast_2d(np.asarray(obs, float))
        outputs = []
        for start in range(0, len(o), 64):
            r = self.vertices[None] - o[start : start + 64, None, :]
            dist = np.linalg.norm(r, axis=-1)
            if np.any(dist == 0):
                raise ValueError("Receiver on vertex")
            a, b, c = [r[:, self.faces[:, i]] for i in range(3)]
            na, nb, nc = [dist[:, self.faces[:, i]] for i in range(3)]
            numerator = np.einsum("ofi,ofi->of", a, np.cross(b, c))
            denominator = (
                na * nb * nc
                + na * np.sum(b * c, axis=-1)
                + nb * np.sum(c * a, axis=-1)
                + nc * np.sum(a * b, axis=-1)
            )
            omega = 2 * np.arctan2(numerator, denominator)
            total = dist[:, self.edge_nodes].sum(axis=-1)
            gap = total - self.edge_length
            if np.any(gap <= 0):
                raise ValueError("Receiver on edge or precision lost near edge")
            log = np.log1p(2 * self.edge_length / gap)
            re = r[:, self.edge_nodes[:, 0]]
            rf = a
            er = np.einsum("eij,oej->oei", self.edge_dyad, re)
            fr = np.einsum("fij,ofj->ofi", self.face_dyad, rf)
            u = 0.5 * (
                np.sum(np.sum(re * er, axis=-1) * log, axis=1)
                - np.sum(np.sum(rf * fr, axis=-1) * omega, axis=1)
            )
            g = -np.einsum("oei,oe->oi", er, log) + np.einsum("ofi,of->oi", fr, omega)
            tensor = np.einsum("eij,oe->oij", self.edge_dyad, log) - np.einsum(
                "fij,of->oij", self.face_dyad, omega
            )
            outputs.append((u, g, tensor))
        return dict(
            potential_m2_s2=G * density * np.concatenate([a[0] for a in outputs]),
            gravity_mGal=G * density * 1e5 * np.concatenate([a[1] for a in outputs]),
            gradient_E=G * density * 1e9 * np.concatenate([a[2] for a in outputs]),
        )


def tetra_boundary(tets):
    """Cancel matching internal triangular faces of a nonoverlapping tetra mesh."""
    v, idx = np.unique(
        np.round(np.asarray(tets).reshape(-1, 3), 10), axis=0, return_inverse=True
    )
    idx = idx.reshape(-1, 4)
    boundary = {}
    for ids in idx:
        for opposite in range(4):
            face = np.delete(ids, opposite).copy()
            a, b, c = v[face]
            if np.dot(np.cross(b - a, c - a), v[ids[opposite]] - a) > 0:
                face = face[[0, 2, 1]]
            key = tuple(sorted(face))
            if key in boundary:
                del boundary[key]
            else:
                boundary[key] = face
    return Polyhedron(v, np.array(list(boundary.values())))


def prism_sum(obs, bounds, densities):
    """Vectorized analytic rectangular-prism sum, exterior nonaligned receivers.

    Nagy et al. (2000), same independent expression as forward_references.prism.
    No point-mass approximation is used for the voxel comparison.
    """
    import itertools

    o = np.asarray(obs, float)
    bounds = np.asarray(bounds, float)
    rho = np.broadcast_to(np.asarray(densities, float), (len(bounds),))
    u = np.zeros(len(o))
    g = np.zeros_like(o)
    t = np.zeros((len(o), 3, 3))
    for start in range(0, len(o), 8):
        for j0 in range(0, len(bounds), 256):
            bb = bounds[j0 : j0 + 256]
            den = rho[j0 : j0 + 256]
            for corner in itertools.product(range(2), repeat=3):
                xyz = (
                    np.stack([bb[:, k, corner[k]] for k in range(3)], axis=-1)[None]
                    - o[start : start + 8, None, :]
                )
                x, y, z = np.moveaxis(xyz, -1, 0)
                r = np.linalg.norm(xyz, axis=-1)
                sign = (-1) ** (3 - sum(corner))
                with np.errstate(divide="ignore", invalid="ignore"):
                    logs = np.log(xyz + r[..., None])
                    angles = np.arctan(
                        np.stack(
                            [y * z / (x * r), x * z / (y * r), x * y / (z * r)], axis=-1
                        )
                    )
                if not np.all(np.isfinite(logs)) or not np.all(np.isfinite(angles)):
                    raise ValueError(
                        "Prism reference excludes coordinate/vertex alignments"
                    )
                u[start : start + 8] += np.sum(
                    sign
                    * den
                    * (
                        x * y * logs[..., 2]
                        + y * z * logs[..., 0]
                        + z * x * logs[..., 1]
                        - 0.5 * np.sum(xyz * xyz * angles, axis=-1)
                    ),
                    axis=1,
                )
                for i in range(3):
                    j, k = [a for a in range(3) if a != i]
                    g[start : start + 8, i] -= np.sum(
                        sign
                        * den
                        * (
                            xyz[..., j] * logs[..., k]
                            + xyz[..., k] * logs[..., j]
                            - xyz[..., i] * angles[..., i]
                        ),
                        axis=1,
                    )
                    t[start : start + 8, i, i] -= np.sum(
                        sign * den * angles[..., i], axis=1
                    )
                for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                    t[start : start + 8, i, j] += np.sum(
                        sign * den * logs[..., k], axis=1
                    )
    for i, j in ((0, 1), (0, 2), (1, 2)):
        t[:, j, i] = t[:, i, j]
    return dict(potential_m2_s2=G * u, gravity_mGal=G * 1e5 * g, gradient_E=G * 1e9 * t)


def ellipsoid_gravity(obs, centre, axes, density, rotation=None):
    """Uniform ellipsoid: independent 1-D ellipsoidal integral, exterior only.

    This is a semi-analytic reference: adaptive 1-D integration at tight tolerance,
    NOT a finite polyhedron approximation or a second 3-D volume integration.
    """
    from scipy.integrate import quad_vec
    from scipy.optimize import brentq

    rot = np.eye(3) if rotation is None else np.asarray(rotation)
    length = max(axes)
    a = np.asarray(axes) / length
    a2 = a * a
    local = (np.asarray(obs) - centre) @ rot / length
    values = []
    coef = np.pi * G * density * np.prod(a)
    for x in local:
        if np.sum(x * x / a2) <= 1:
            raise ValueError("Exterior ellipsoid reference only")
        lam = brentq(
            lambda s: np.sum(x * x / (a2 + s)) - 1, 0, float(np.dot(x, x)), xtol=1e-13
        )

        def integrand(s):
            d = a2 + s
            inv = 1 / np.sqrt(np.prod(d))
            return np.r_[(1 - np.sum(x * x / d)) * inv, inv / d]

        integ, err = quad_vec(integrand, lam, np.inf, epsabs=2e-12, epsrel=2e-12)
        if err > 1e-9:
            raise RuntimeError("Ellipsoid reference integral did not converge")
        d = a2 + lam
        delta = np.sqrt(np.prod(d))
        denom = np.sum(x * x / d**2)
        u = coef * length**2 * integ[0]
        g = -2 * coef * length * x * integ[1:]
        tensor = (
            -2
            * coef
            * (np.diag(integ[1:]) - 2 * np.outer(x / d, x / d) / (delta * denom))
        )
        values.append((u, rot @ g, rot @ tensor @ rot.T))
    return dict(
        potential_m2_s2=np.array([a[0] for a in values]),
        gravity_mGal=np.array([a[1] for a in values]) * 1e5,
        gradient_E=np.array([a[2] for a in values]) * 1e9,
    )
