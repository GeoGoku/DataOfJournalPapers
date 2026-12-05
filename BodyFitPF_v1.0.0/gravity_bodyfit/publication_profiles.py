"""Additional response profiles for the expanded manuscript figure set.

These are new forward evaluations, not interpolations of the 49-point grids.
The original convergence and cost experiments are unchanged.

Directly evaluated 121-receiver response profiles. Receiver terrain has no source contribution in isolated-body benchmarks.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
from pathlib import Path
import json
import numpy as np
from .accuracy_geometry import TerrainModel, irregular_body
from .forward import gravity, magnetics
from .forward_references import sphere_gravity
from .polyhedron_reference import ellipsoid_gravity
from .magnetic_references import ellipsoid_magnetics, polyhedron_magnetics

ROOT = Path(__file__).parent


def errors(a, b):
    """Return relative global norms and maximum absolute component errors for matching field dictionaries."""
    return {
        k: dict(
            relative_l2=float(np.linalg.norm(a[k] - b[k]) / np.linalg.norm(b[k])),
            max_absolute=float(np.max(abs(a[k] - b[k]))),
        )
        for k in b
    }


def main():
    """Run the documented module workflow and write its designated output files."""
    xy = np.c_[np.linspace(-310, 310, 121), np.zeros(121)]
    hh, _ = TerrainModel().horizons_at(xy)
    obs = np.c_[xy, hh[:, 0] - 30]
    data = {"observations": obs}
    rows = []
    checks = {}

    def put(prefix, fields):
        data.update({prefix + "_" + k: v for k, v in fields.items()})

    curved = np.load(ROOT / "results_accuracy/curved.npz")
    magnetic = np.load(ROOT / "results_publication/ellipsoid.npz")
    for shape in ("sphere", "tilted_ellipsoid"):
        ref = (
            sphere_gravity(obs, magnetic["centre"], 100.0, 2000.0)
            if shape == "sphere"
            else ellipsoid_gravity(
                obs, magnetic["centre"], magnetic["axes"], 2000.0, magnetic["rotation"]
            )
        )
        put(shape + "_reference", ref)
        for degree in (1, 2):
            cells = curved[f"{shape}_p{degree}_cells"]
            got = gravity(obs, cells, 2000.0, order=8)
            put(f"{shape}_p{degree}", got)
            high = gravity(obs[::12], cells, 2000.0, order=12)
            qdiff = errors({k: v[::12] for k, v in got.items()}, high)
            checks[f"{shape}_p{degree}_quadrature"] = (
                max(v["relative_l2"] for v in qdiff.values()) < 1e-9
            )
            rows.append(
                dict(
                    shape=shape,
                    degree=degree,
                    cells=len(cells),
                    order=8,
                    errors=errors(got, ref),
                    q8_q12_selected=qdiff,
                )
            )
            print(shape, degree, "complete", flush=True)
    mref = ellipsoid_magnetics(
        obs,
        magnetic["centre"],
        magnetic["axes"],
        magnetic["reference_M"],
        magnetic["rotation"],
    )
    got = magnetics(obs, magnetic["finest_cells"], magnetic["finest_M"], order=7)
    high = magnetics(
        obs[::12], magnetic["finest_cells"], magnetic["finest_M"], order=11
    )
    put("mag_ellipsoid_reference", mref)
    put("mag_ellipsoid_computed", got)
    qdiff = errors({k: v[::12] for k, v in got.items()}, high)
    checks["mag_ellipsoid_quadrature"] = (
        max(v["relative_l2"] for v in qdiff.values()) < 1e-9
    )
    rows.append(
        dict(
            shape="mag_ellipsoid",
            degree=2,
            cells=864,
            order=7,
            errors=errors(got, mref),
            q7_q11_selected=qdiff,
        )
    )
    for concave in (False, True):
        name = "concave" if concave else "convex"
        poly, cells = irregular_body(concave)
        for physics in ("gravity", "magnetic"):
            ref = (
                poly.gravity(obs, 2000.0)
                if physics == "gravity"
                else polyhedron_magnetics(poly, obs, [32.0, -21.0, 17.0])
            )
            put(name + "_" + physics + "_reference", ref)
            for order in (4, 8):
                got = (
                    gravity(obs, cells, 2000.0, order)
                    if physics == "gravity"
                    else magnetics(obs, cells, [32.0, -21.0, 17.0], order)
                )
                put(f"{name}_{physics}_q{order}", got)
                e = errors(got, ref)
                rows.append(dict(shape=name, physics=physics, order=order, errors=e))
                if order == 8:
                    checks[name + "_" + physics + "_analytic"] = (
                        max(v["relative_l2"] for v in e.values()) < 1e-11
                    )
    for key, value in data.items():
        checks["finite_" + key] = bool(np.all(np.isfinite(value)))
        if key.endswith(("gradient_E", "gradient_nT_m")):
            scale = max(np.max(abs(value)), 1e-30)
            checks["trace_" + key] = bool(
                np.max(abs(np.trace(value, axis1=1, axis2=2))) / scale < 1e-10
            )
            checks["symmetry_" + key] = bool(
                np.max(abs(value - value.swapaxes(1, 2))) / scale < 1e-10
            )
    np.savez_compressed(ROOT / "results_publication/response_profiles.npz", **data)
    report = dict(
        all_passed=all(checks.values()),
        checks=checks,
        rows=rows,
        receivers="121 points, x=-310..310 m, y=0, z=piecewise planar terrain minus 30 m",
        note="Terrain positions the receivers only; it adds no sources in isolated-body profiles.",
    )
    (ROOT / "results_publication/response_profiles.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    assert report["all_passed"], {k: v for k, v in checks.items() if not v}
    print("Profile checks passed:", len(checks), flush=True)


if __name__ == "__main__":
    main()
