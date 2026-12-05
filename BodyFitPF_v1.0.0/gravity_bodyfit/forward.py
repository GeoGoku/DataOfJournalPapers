"""Exterior 3-D gravity and magnetic integral modeling on Q1/Q2 hexes.

Gravity: U=+G integral rho/R, g=grad U, T_ij=d g_i / d observer x_j.
Outputs: potential m2/s2, gravity mGal, gradient E (1e-9 s^-2).
Magnetics: H=-grad phi, B_anomaly=mu0 H in air; phi A, B nT,
gradient d B_i / d observer x_j in nT/m. M is cell-constant in A/m.
No field PDE. Volume quadrature retains physical distance and det(J).

Production exterior forward operators. All distances and derivatives are evaluated in physical coordinates; density and magnetization are constant in each cell.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import heapq
import itertools
import numpy as np
from .kernels import G, quadrature
from .forward_mesh import mesh_quality, check_exterior, split_hex

MU0 = 4 * np.pi * 1e-7
PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
VERSION = "1.0.0"


def _evaluate(obs, cells, properties, order, magnetic=False):
    """Map quadrature to physical coordinates before evaluating the common kernel."""
    from .mapped_geometry import mapped_quadrature, degree_of

    q, w = mapped_quadrature(cells, degree_of(cells), order)
    return _evaluate_quadrature(obs, q, w, properties, magnetic)


def _evaluate_quadrature(obs, q, w, properties, magnetic=False):
    """Accumulate ten independent physical outputs in bounded blocks.

    q and w have shapes (ncell, nquad, 3) and (ncell, nquad); w includes
    the physical Jacobian and reference weights. Columns are potential,
    the three vector entries and the six symmetric tensor entries in PAIRS.
    The factor 100 is mu0/(4*pi) times 1e9 for nT conversion.
    """
    out = np.zeros((len(obs), 10))
    for i in range(0, len(obs), 8):
        for j in range(0, len(q), 48):
            r = q[None, j : j + 48] - obs[i : i + 8, None, None, :]
            r2 = np.einsum("ocqd,ocqd->ocq", r, r)
            if np.any(r2 == 0):
                raise ValueError("Receiver coincides with quadrature point")
            ir = 1 / np.sqrt(r2)
            ir3 = ir / r2
            ir5 = ir3 / r2
            weight = w[None, j : j + 48]
            if magnetic:
                m = properties[None, j : j + 48, None, :]
                s = np.sum(r * m, axis=-1)
                values = [-s * ir3 / (4 * np.pi)]
                values += [
                    100 * (3 * r[..., k] * s * ir5 - m[..., k] * ir3) for k in range(3)
                ]
                values += [
                    100
                    * (
                        15 * r[..., a] * r[..., b] * s * ir5 / r2
                        - 3
                        * ((a == b) * s + r[..., a] * m[..., b] + r[..., b] * m[..., a])
                        * ir5
                    )
                    for a, b in PAIRS
                ]
            else:
                weight = weight * properties[None, j : j + 48, None]
                values = [G * ir] + [G * 1e5 * r[..., k] * ir3 for k in range(3)]
                values += [
                    G * 1e9 * (3 * r[..., a] * r[..., b] * ir5 - (a == b) * ir3)
                    for a, b in PAIRS
                ]
            for k, v in enumerate(values):
                out[i : i + 8, k] += np.sum(v * weight, axis=(1, 2))
    return out


def _pack(a, magnetic=False):
    """Restore the full symmetric tensor and attach physical-unit field names."""
    tensor = np.empty((len(a), 3, 3))
    for k, (i, j) in enumerate(PAIRS):
        tensor[:, i, j] = tensor[:, j, i] = a[:, 4 + k]
    if magnetic:
        return dict(potential_A=a[:, 0], field_nT=a[:, 1:4], gradient_nT_m=tensor)
    return dict(potential_m2_s2=a[:, 0], gravity_mGal=a[:, 1:4], gradient_E=tensor)


def _inputs(obs, cells, properties, magnetic, check):
    """Normalize array shapes and discard zero-property cells before exterior checks."""
    o = np.asarray(obs, float)
    c = np.asarray(cells, float)
    p = np.asarray(properties, float)
    if o.ndim != 2 or o.shape[1] != 3 or not np.all(np.isfinite(o)):
        raise ValueError("Observations must be finite (nobs,3)")
    from .mapped_geometry import degree_of, mapped_quality, check_mapped_exterior

    degree = degree_of(c)
    p = np.broadcast_to(p, (len(c), 3) if magnetic else (len(c),)).copy()
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite source property")
    active = np.any(p != 0, axis=1) if magnetic else p != 0
    c, p = c[active], p[active]
    if check and len(c):
        if degree == 1:
            mesh_quality(c)
        else:
            mapped_quality(c, degree)
        check_mapped_exterior(o, c)
    return o, c, p


def gravity(obs, cells, density, order=6, check=True):
    """GRAVITY calculates exterior potential, acceleration and its gradient.

    Notes:
        Coordinates are meters in a right-handed frame with z positive down.
        Q1/Q2 specifies geometry; density is constant within each active cell.
        Increasing order changes quadrature, not the represented boundary.
    Input:
        obs       (nobs, 3) finite observation coordinates, m.
        cells     (ncell, 8, 3) Q1 or (ncell, 27, 3) Q2 nodes, m.
        density   Scalar or (ncell,) density contrast, kg/m^3; signed values allowed.
        order     Gauss points per reference axis; default 6 (order^3 per cell).
        check     Validate geometry and exterior receivers; default True.
    Output:
        Dictionary with potential_m2_s2 (nobs,), gravity_mGal (nobs, 3),
        and gradient_E (nobs, 3, 3), where 1 E = 1e-9 s^-2.
        U is positive, g = grad(U), and T_ij = d(g_i)/d(x_j).
    Update records:
        Tao Chen    05-Dec-2026    Documented the retained publication API.
    See also: magnetics, adaptive_gravity.
    """
    o, c, p = _inputs(obs, cells, density, False, check)
    return _pack(_evaluate(o, c, p, order) if len(c) else np.zeros((len(o), 10)))


def magnetics(obs, cells, magnetization, order=6, check=True):
    """MAGNETICS calculates exterior fields for prescribed magnetization.

    Notes:
        The observation region is nonmagnetic and outside active source cells.
        All derivatives are with respect to physical observation coordinates.
        Use solve_magnetization first when self-demagnetization is required.
    Input:
        obs            (nobs, 3) coordinates, m; z is positive down.
        cells          (ncell, 8, 3) or (ncell, 27, 3) geometry nodes, m.
        magnetization  A vector or array broadcastable to (ncell, 3), A/m.
        order          Gauss points per reference axis; default 6.
        check          Validate geometry and exterior receivers; default True.
    Output:
        potential_A (nobs,), field_nT (nobs, 3), and
        gradient_nT_m (nobs, 3, 3) in a dictionary.
        H = -grad(phi); B = mu0 H; C_ik = d(B_i)/d(x_k).
    Update records:
        Tao Chen    05-Dec-2026    Documented the retained publication API.
    See also: magnetics_many, solve_magnetization, total_field.
    """
    o, c, p = _inputs(obs, cells, magnetization, True, check)
    a = _evaluate(o, c, p, order, True) if len(c) else np.zeros((len(o), 10))
    return _pack(a, True)


def magnetics_many(obs, cells, magnetizations, order=7, check=True):
    """MAGNETICS_MANY evaluates multiple prescribed magnetizations.

    Notes:
        Integrated Newton derivatives are shared within receiver/source blocks.
        The full receiver-by-cell sensitivity matrix is not stored.
    Input:
        obs             (nobs, 3) exterior observation coordinates, m.
        cells           (ncell, 8, 3) or (ncell, 27, 3) nodes, m.
        magnetizations  (nscenario, ncell, 3) cell magnetizations, A/m.
        order           Gauss points per reference axis; default 7.
        check           Validate geometry and exterior receivers; default True.
    Output:
        The keys and units of magnetics, with an initial scenario dimension:
        potential_A (nscenario, nobs), field_nT (nscenario, nobs, 3),
        gradient_nT_m (nscenario, nobs, 3, 3).
    Update records:
        Tao Chen    05-Dec-2026    Documented array shapes and shared kernels.
    See also: magnetics, total_field.
    """
    o = np.asarray(obs, float)
    c = np.asarray(cells, float)
    m = np.asarray(magnetizations, float)
    if m.ndim != 3 or m.shape[1:] != (len(c), 3) or not np.all(np.isfinite(m)):
        raise ValueError("M must be finite (nscenario,ncell,3)")
    if o.ndim != 2 or o.shape[1] != 3 or not np.all(np.isfinite(o)):
        raise ValueError("Finite (nobs,3) observations required")
    active = np.any(m != 0, axis=(0, 2))
    c = c[active]
    m = m[:, active]
    from .mapped_geometry import (
        degree_of,
        mapped_quality,
        check_mapped_exterior,
        mapped_quadrature,
    )

    degree = degree_of(c)
    if check and len(c):
        mapped_quality(c)
        check_mapped_exterior(o, c)
    ns = len(m)
    pot = np.zeros((ns, len(o)))
    field = np.zeros((ns, len(o), 3))
    grad = np.zeros((ns, len(o), 3, 3))
    if len(c):
        q, w = mapped_quadrature(c, degree, order)
        for i in range(0, len(o), 6):
            for j in range(0, len(c), 32):
                r = q[None, j : j + 32] - o[i : i + 6, None, None, :]
                r2 = np.sum(r * r, axis=-1)
                if np.any(r2 == 0):
                    raise ValueError("Receiver on quadrature source")
                inv3 = r2**-1.5
                inv5 = inv3 / r2
                inv7 = inv5 / r2
                ww = w[None, j : j + 32]
                k1 = np.sum(r * inv3[..., None] * ww[..., None], axis=2)
                k2 = np.empty(k1.shape[:2] + (3, 3))
                k3 = np.empty(k1.shape[:2] + (3, 3, 3))
                for a, b in PAIRS:
                    v = np.sum(
                        (3 * r[..., a] * r[..., b] * inv5 - (a == b) * inv3) * ww,
                        axis=-1,
                    )
                    k2[:, :, a, b] = k2[:, :, b, a] = v
                for a, b, k in itertools.combinations_with_replacement(range(3), 3):
                    v = np.sum(
                        (
                            15 * r[..., a] * r[..., b] * r[..., k] * inv7
                            - 3
                            * (
                                (a == b) * r[..., k]
                                + (a == k) * r[..., b]
                                + (b == k) * r[..., a]
                            )
                            * inv5
                        )
                        * ww,
                        axis=-1,
                    )
                    for aa, bb, kk in set(itertools.permutations((a, b, k))):
                        k3[:, :, aa, bb, kk] = v
                mm = m[:, j : j + 32]
                pot[:, i : i + 6] -= np.einsum("ocj,acj->ao", k1, mm) / (4 * np.pi)
                field[:, i : i + 6] += 100 * np.einsum("ocij,acj->aoi", k2, mm)
                grad[:, i : i + 6] += 100 * np.einsum("ocijk,acj->aoik", k3, mm)
    return dict(potential_A=pot, field_nT=field, gradient_nT_m=grad)


def total_field(anomaly_nT, background_nT):
    """TOTAL_FIELD evaluates the exact anomaly and the linear projection.

    Notes:
        The rationalized magnitude difference avoids cancellation for small
        anomalies. Exact conversion does not remove forward-integration errors.
    Input:
        anomaly_nT     Anomalous induction, nT; last array dimension is 3.
        background_nT  Nonzero background induction, nT; broadcasts with anomaly.
    Output:
        exact_nT = |B0 + Ba| - |B0|, linear_nT = dot(B0, Ba)/|B0|,
        and projection_error_nT = exact_nT - linear_nT, in a dictionary.
        Output shapes equal the broadcast input shape without its final axis.
    Update records:
        Tao Chen    05-Dec-2026    Clarified units, shapes and approximation.
    See also: magnetics.
    """
    a, b = np.broadcast_arrays(
        np.asarray(anomaly_nT, float), np.asarray(background_nT, float)
    )
    if (
        a.ndim == 0
        or a.shape[-1] != 3
        or not np.all(np.isfinite(a))
        or not np.all(np.isfinite(b))
    ):
        raise ValueError("Finite magnetic vectors with last dimension 3 required")
    bnorm = np.linalg.norm(b, axis=-1)
    if np.any(bnorm == 0):
        raise ValueError("Background field must be nonzero")
    dot = np.sum(a * b, axis=-1)
    exact = (2 * dot + np.sum(a * a, axis=-1)) / (
        np.linalg.norm(a + b, axis=-1) + bnorm
    )
    linear = dot / bnorm
    return dict(exact_nT=exact, linear_nT=linear, projection_error_nT=exact - linear)


def adaptive_gravity(obs, cells, density, atol=(1e-9, 1e-5, 1e-3), max_depth=9):
    """ADAPTIVE_GRAVITY controls exterior Q1 quadrature by subdivision.

    Notes:
        The maximum of the 3/5 and 5/7 order differences estimates local error.
        This estimator is empirical, not a rigorous error bound. Exceeding
        the depth or resource limit raises RuntimeError, not an unchecked result.
    Input:
        obs        (nobs, 3) exterior coordinates, m.
        cells      (ncell, 8, 3) Q1 nodes, m; Q2 is not supported here.
        density    Scalar or (ncell,) density contrast, kg/m^3.
        atol       Positive absolute U/g/T tolerances, respectively in
                   m^2/s^2, mGal and E; default (1e-9, 1e-5, 1e-3).
        max_depth  Nonnegative subdivision limit; default 9.
    Output:
        (fields, stats): fields has the keys and shapes of gravity;
        stats records quadrature-point work, accepted patches, deepest level,
        and maximum accumulated estimated errors for the 10 stored components.
    Update records:
        Tao Chen    05-Dec-2026    Documented tolerances and failure behavior.
    See also: gravity.
    """
    atol = np.asarray(atol, float)
    if atol.shape != (3,) or not np.all(np.isfinite(atol)) or np.any(atol <= 0):
        raise ValueError(
            "Three finite positive absolute tolerances required for U, g and T"
        )
    if (
        isinstance(max_depth, (bool, np.bool_))
        or not isinstance(max_depth, (int, np.integer))
        or max_depth < 0
    ):
        raise ValueError("Maximum refinement depth must be a nonnegative integer")
    o, c, p = _inputs(obs, cells, density, False, True)
    if c.shape[1] != 8:
        raise ValueError("Adaptive subdivision currently supports Q1 cells only")
    tolerance = np.r_[atol[0], np.repeat(atol[1], 3), np.repeat(atol[2], 6)]
    if np.any(tolerance <= 0):
        raise ValueError("Positive absolute tolerances required")
    stats = dict(evaluated_points=0, accepted_patches=0, max_depth=0)
    out = np.zeros((len(o), 10))
    estimates = out.copy()

    def evaluate_patch(point, cell, rho, depth):
        vals = []
        for order in (3, 5, 7):
            vals.append(_evaluate(point[None], cell[None], np.array([rho]), order)[0])
            stats["evaluated_points"] += order**3
        err = np.maximum(abs(vals[2] - vals[1]), abs(vals[1] - vals[0]))
        stats["max_depth"] = max(stats["max_depth"], depth)
        return vals[2], err

    for i, point in enumerate(o):
        heap = []
        serial = 0
        for cell, rho in zip(c, p):
            a, e = evaluate_patch(point, cell, rho, 0)
            out[i] += a
            estimates[i] += e
            heapq.heappush(
                heap, (-float(np.max(e / tolerance)), serial, cell, rho, 0, a, e)
            )
            serial += 1
        while np.any(estimates[i] > tolerance):
            _, _, cell, rho, depth, old, olderr = heapq.heappop(heap)
            if depth == max_depth:
                raise RuntimeError("Adaptive gravity failed tolerance at maximum depth")
            if len(heap) > 200000:
                raise RuntimeError("Adaptive gravity exceeded patch limit")
            out[i] -= old
            estimates[i] -= olderr
            for child in split_hex(cell):
                a, e = evaluate_patch(point, child, rho, depth + 1)
                out[i] += a
                estimates[i] += e
                heapq.heappush(
                    heap,
                    (
                        -float(np.max(e / tolerance)),
                        serial,
                        child,
                        rho,
                        depth + 1,
                        a,
                        e,
                    ),
                )
                serial += 1
            estimates[i] = np.maximum(estimates[i], 0)
        stats["accepted_patches"] += len(heap)
    stats["max_estimated_absolute_errors"] = (
        estimates.max(axis=0).tolist() if len(o) else [0.0] * 10
    )
    return _pack(out), stats
