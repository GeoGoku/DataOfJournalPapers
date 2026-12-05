"""Publication closure campaign: independent magnetic validation and cost.

Run stages sequentially. JSON rows are saved after each expensive model so
interrupted experiments can be inspected. Timings are descriptive, not claims
of hardware-independent acceleration.

Publication verification of anisotropy, remanence and self-demagnetization. Individual stages write their status and reference comparisons.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse, json, time, platform, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .forward import gravity, magnetics, magnetics_many, total_field, adaptive_gravity
from .mapped_geometry import mapped_quality, mapped_quadrature, mapped_centres
from .accuracy_geometry import curved_mesh, irregular_body, TerrainModel, voxels
from .accuracy_experiments import receivers, esa_field
from .magnetization import susceptibility, demag_operator, solve_magnetization
from .magnetic_references import (
    ellipsoid_magnetization,
    ellipsoid_magnetics,
    polyhedron_magnetics,
)
from .polyhedron_reference import prism_sum
from .kernels import G

ROOT = Path(__file__).parent
OUT = ROOT / "results_publication"
MAGKEYS = ("potential_A", "field_nT", "gradient_nT_m")


def save(name, data):
    """Write the result record in the module output directory."""
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
    )


def errors(a, b):
    """Return relative global norms and maximum absolute component errors for matching field dictionaries."""
    return {
        k: dict(
            relative_l2=float(
                np.linalg.norm(a[k] - b[k]) / max(np.linalg.norm(b[k]), 1e-30)
            ),
            max_absolute=float(np.max(abs(a[k] - b[k]))),
        )
        for k in b
    }


def ellipsoid(resume=False):
    """Run Q1/Q2 convergence with coupled anisotropy, remanence and self-demagnetization."""
    axes = np.array([125.0, 80.0, 48.0])
    centre = np.array([10.0, -15.0, 180.0])
    rot = Rotation.from_euler("xyz", [23, 31, 17], degrees=True).as_matrix()
    chi = susceptibility([0.3, 1.2, 2.1], [20, 35, -25])
    b0 = np.array([22500.0, 7500.0, 44017.04215414752])
    mr = np.array([12.0, -18.0, 6.0])
    obs = receivers(TerrainModel())
    mref, nn = ellipsoid_magnetization(axes, rot, chi, b0, mr)
    ref = ellipsoid_magnetics(obs, centre, axes, mref, rot)
    rows = []
    data = {
        "observations": obs,
        "axes": axes,
        "centre": centre,
        "rotation": rot,
        "chi": chi,
        "background_nT": b0,
        "remanence_A_m": mr,
        "reference_M": mref,
    }
    data.update({"reference_" + k: v for k, v in ref.items()})
    if resume and (OUT / "ellipsoid.json").exists():
        rows = json.loads((OUT / "ellipsoid.json").read_text())["rows"]
        with np.load(OUT / "ellipsoid.npz") as old:
            data.update({k: old[k] for k in old.files})
    for n in (2, 4, 6):
        for degree in (1, 2):
            if any(r["n"] == n and r["degree"] == degree for r in rows):
                continue
            cells = curved_mesh(n, degree, axes, centre, rot)
            quality = mapped_quality(cells)
            start = time.perf_counter()
            d, assembly = demag_operator(cells, order=8, near_atol=1e-8)
            m, solver = solve_magnetization(cells, chi, b0, mr, operator=d)
            demag_seconds = time.perf_counter() - start
            got = magnetics(obs, cells, m, order=7, check=False)
            fixed = magnetics(obs, cells, mref, order=7, check=False)
            sel = np.arange(0, len(obs), 8)
            higher = magnetics(obs[sel], cells, m, order=11, check=False)
            _, w = mapped_quadrature(cells, degree, 5)
            vol = w.sum(axis=1)
            mean = np.average(m, axis=0, weights=vol)
            row = dict(
                n=n,
                degree=degree,
                cells=len(cells),
                quality=quality,
                assembly=assembly,
                solver=solver,
                demag_total_seconds=demag_seconds,
                errors=errors(got, ref),
                prescribed_M_errors=errors(fixed, ref),
                quadrature_7_11=errors({k: v[sel] for k, v in got.items()}, higher),
                mean_M_relative=float(
                    np.linalg.norm(mean - mref) / np.linalg.norm(mref)
                ),
                M_volume_rms_relative=float(
                    np.sqrt(np.sum(vol[:, None] * (m - mref) ** 2) / sum(vol))
                    / np.linalg.norm(mref)
                ),
            )
            # Consistency of a uniform analytic M with the discrete internal field.
            discrete_hd = (d @ np.tile(mref, len(cells))).reshape(-1, 3)
            row["analytic_uniform_internal_field_relative"] = float(
                np.linalg.norm(discrete_hd + nn @ mref)
                / (np.sqrt(len(cells)) * np.linalg.norm(nn @ mref))
            )
            if n == 6 and degree == 2:
                d2, as2 = demag_operator(cells, order=12, near_atol=1e-8)
                m2, so2 = solve_magnetization(cells, chi, b0, mr, operator=d2)
                row["surface_8_12_M_relative"] = float(
                    np.linalg.norm(m2 - m) / np.linalg.norm(m2)
                )
                row["surface_12_assembly"] = as2
                data.update(
                    {
                        "finest_cells": cells,
                        "finest_M": m,
                        "finest_centres": mapped_centres(cells),
                    }
                )
            rows.append(row)
            data.update({f"n{n}_p{degree}_" + k: v for k, v in got.items()})
            save(
                "ellipsoid.json",
                dict(
                    axes_m=axes.tolist(),
                    centre_m=centre.tolist(),
                    rotation_xyz_deg=[23, 31, 17],
                    chi=chi.tolist(),
                    chi_principal=[0.3, 1.2, 2.1],
                    chi_rotation_xyz_deg=[20, 35, -25],
                    background_nT=b0.tolist(),
                    remanence_A_m=mr.tolist(),
                    analytic_M_A_m=mref.tolist(),
                    demag_tensor=nn.tolist(),
                    chi_N_commutator_norm=float(np.linalg.norm(chi @ nn - nn @ chi)),
                    rows=rows,
                ),
            )
            np.savez_compressed(OUT / "ellipsoid.npz", **data)
            print("ellipsoid", n, degree, len(cells), row["errors"], flush=True)


def polyhedra():
    """Verify fixed convex and concave boundaries against independent polyhedral references."""
    obs = receivers(TerrainModel())
    m = np.array([32.0, -21.0, 17.0])
    rows = []
    external = []
    data = {"observations": obs, "magnetization": m}
    for concave in (False, True):
        name = "concave" if concave else "convex"
        p, cells = irregular_body(concave)
        ref = polyhedron_magnetics(p, obs, m)
        # Independent ESA/TUM analytical gravity derivatives, converted by
        # Poisson's relation; fourth-order FD only for this cross-check gradient.
        sel = obs[::12]
        eg, info = esa_field(p, sel, 1.0)
        ep = -(eg["gravity_mGal"] / (G * 1e5)) @ m / (4 * np.pi)
        eb = 100 * np.einsum("oij,j->oi", eg["gradient_E"] / (G * 1e9), m)
        grads = []
        for h in (0.04, 0.02):
            grad = np.empty((len(sel), 3, 3))
            for k in range(3):
                shifts = np.array([-2, -1, 1, 2]) * h
                points = np.concatenate([sel + s * np.eye(3)[k] for s in shifts])
                gg, _ = esa_field(p, points, 1.0)
                bb = 100 * np.einsum(
                    "oij,j->oi", gg["gradient_E"] / (G * 1e9), m
                ).reshape(4, len(sel), 3)
                grad[:, :, k] = (bb[0] - 8 * bb[1] + 8 * bb[2] - bb[3]) / (12 * h)
            grads.append(grad)
        check = errors(
            polyhedron_magnetics(p, sel, m),
            dict(potential_A=ep, field_nT=eb, gradient_nT_m=grads[-1]),
        )
        external.append(
            dict(
                shape=name,
                errors=check,
                fd_h_m=[0.04, 0.02],
                fd_step_change=float(
                    np.linalg.norm(grads[0] - grads[1]) / np.linalg.norm(grads[1])
                ),
                software=info,
            )
        )
        for q in (2, 4, 6, 8, 10):
            start = time.perf_counter()
            got = magnetics(obs, cells, m, q, check=False)
            row = dict(
                shape=name,
                order=q,
                cells=len(cells),
                seconds=time.perf_counter() - start,
                errors=errors(got, ref),
            )
            rows.append(row)
            print("poly_mag", name, q, row["errors"], flush=True)
        data.update(
            {
                name + "_cells": cells,
                name + "_vertices": p.vertices,
                name + "_faces": p.faces,
            }
        )
        data.update({name + "_reference_" + k: v for k, v in ref.items()})
        data.update({name + "_computed_" + k: v for k, v in got.items()})
    save("polyhedra.json", dict(rows=rows, external=external))
    np.savez_compressed(OUT / "polyhedra.npz", **data)


def near_field():
    """Check close-receiver quadrature against an independent analytic reference."""
    p, cells = irregular_body(False)
    tri = p.vertices[p.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    selected = [0, 3, 7, 11]
    obs = tri[selected].mean(axis=1) + 2 * normal[selected]
    ref = p.gravity(obs, 2000.0)
    start = time.perf_counter()
    got, info = adaptive_gravity(obs, cells, 2000.0, atol=(2e-9, 2e-5, 2e-3))
    save(
        "near_field.json",
        dict(
            seconds=time.perf_counter() - start,
            errors=errors(got, ref),
            stats=info,
            change="Cached reference basis and Gaussian rules; same 3/5/7 estimator and tolerance as previous campaign",
        ),
    )


def main():
    """Run the documented module workflow and write its designated output files."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["all", "ellipsoid", "polyhedra", "near_field"],
        default="all",
    )
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    stages = (
        ["polyhedra", "ellipsoid", "near_field"]
        if args.stage == "all"
        else [args.stage]
    )
    for name in stages:
        save("status_" + name + ".json", dict(complete=False))
        start = time.perf_counter()
        if name == "ellipsoid":
            ellipsoid(args.resume)
        else:
            globals()[name]()
        save(
            "status_" + name + ".json",
            dict(complete=True, seconds=time.perf_counter() - start),
        )
    save(
        "environment.json",
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            platform=platform.platform(),
            processor=platform.processor(),
            threads=1,
        ),
    )


if __name__ == "__main__":
    main()
