"""Independent analytic references (not used by the Q1 production integrator).

Rectangular-prism potential/derivatives: Nagy et al. (2000), as documented by
Choclo. Restricted to nondegenerate exterior points away from vertex alignments.
Sphere magnetization: M=(I+chi/3)^-1(chi H0+Mr); exterior field is a dipole.

Independent prism and sphere references used to verify the production integrator. These functions are verification utilities with the stated geometric restrictions.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import itertools
import numpy as np
from .kernels import G
from .forward import MU0


def prism(obs, bounds, density):
    """Evaluate a constant-density prism with analytic formulas; exclude degenerate coordinate alignments."""
    obs = np.asarray(obs, float)
    u = np.zeros(len(obs))
    g = np.zeros_like(obs)
    t = np.zeros((len(obs), 3, 3))
    for corner in itertools.product(range(2), repeat=3):
        xyz = np.array([bounds[k][corner[k]] for k in range(3)]) - obs
        x, y, z = xyz.T
        r = np.linalg.norm(xyz, axis=1)
        s = (-1) ** (3 - sum(corner))
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(xyz + r[:, None])
            angles = np.arctan(
                np.stack([y * z / (x * r), x * z / (y * r), x * y / (z * r)], axis=-1)
            )
        if not np.all(np.isfinite(logs)) or not np.all(np.isfinite(angles)):
            raise ValueError("Analytic prism reference excludes degenerate alignments")
        u += s * (
            x * y * logs[:, 2]
            + y * z * logs[:, 0]
            + z * x * logs[:, 1]
            - 0.5 * np.sum(xyz * xyz * angles, axis=1)
        )
        for i in range(3):
            j, k = [q for q in range(3) if q != i]
            g[:, i] -= s * (
                xyz[:, j] * logs[:, k]
                + xyz[:, k] * logs[:, j]
                - xyz[:, i] * angles[:, i]
            )
            t[:, i, i] -= s * angles[:, i]
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            t[:, i, j] += s * logs[:, k]
            t[:, j, i] = t[:, i, j]
    return dict(
        potential_m2_s2=G * density * u,
        gravity_mGal=G * density * 1e5 * g,
        gradient_E=G * density * 1e9 * t,
    )


def sphere_gravity(obs, centre, radius, density):
    """Return exact exterior U, g and T for a uniform sphere; inputs use m and kg/m^3."""
    r = np.asarray(centre) - np.asarray(obs)
    r2 = np.sum(r * r, axis=1)
    if np.any(r2 <= radius**2):
        raise ValueError("Exterior sphere reference only")
    mass = 4 * np.pi / 3 * radius**3 * density
    t = (
        3 * r[:, :, None] * r[:, None, :] / r2[:, None, None] ** 2.5
        - np.eye(3) / r2[:, None, None] ** 1.5
    )
    return dict(
        potential_m2_s2=G * mass / np.sqrt(r2),
        gravity_mGal=G * mass * 1e5 * r / r2[:, None] ** 1.5,
        gradient_E=G * mass * 1e9 * t,
    )


def sphere_magnetization(chi, background_nT, remanence=(0, 0, 0)):
    """Return uniform M (A/m) from the isotropic shape tensor I/3 and a scalar or tensor susceptibility."""
    c = np.asarray(chi, float)
    if c.ndim == 0:
        c = float(c) * np.eye(3)
    rhs = c @ (np.asarray(background_nT) * 1e-9 / MU0) + remanence
    return np.linalg.solve(np.eye(3) + c / 3, rhs)


def dipole(obs, centre, moment):
    """Magnetic moment A m2; analytic scalar potential and B, exterior only."""
    r = np.asarray(obs) - centre
    r2 = np.sum(r * r, axis=1)
    mr = r @ moment
    return dict(
        potential_A=mr / r2**1.5 / (4 * np.pi),
        field_nT=100
        * (3 * r * mr[:, None] / r2[:, None] ** 2.5 - moment / r2[:, None] ** 1.5),
    )
