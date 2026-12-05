"""Forward-only accuracy campaign. Run: python -m gravity_bodyfit.accuracy_experiments.

New results are kept separate from the first forward campaign. ESA reference:
pip install --no-deps --target .work/polyhedral_reference polyhedral-gravity==3.4.1

Separate geometric, quadrature, near-field and terrain checks. Running this module replaces the selected results_accuracy files.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, itertools, json, platform, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .forward import gravity, adaptive_gravity, _evaluate_quadrature, _pack
from .forward_mesh import split_hex, mesh_quality
from .forward_references import sphere_gravity
from .polyhedron_reference import Polyhedron, ellipsoid_gravity, prism_sum
from .accuracy_geometry import (
    curved_mesh,
    mapped_quadrature,
    mapped_quality,
    irregular_body,
    perturb_interior,
    TerrainModel,
    voxels,
)

ROOT = Path(__file__).parent
OUT = ROOT / "results_accuracy"
KEYS = ("potential_m2_s2", "gravity_mGal", "gradient_E")


def save(name, value):
    """Write the result record in the module output directory."""
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def errors(a, b):
    """Return relative global norms and maximum absolute component errors for matching field dictionaries."""
    out = {}
    for k in KEYS:
        delta = a[k] - b[k]
        flat = b[k].reshape(len(b[k]), -1)
        diff = delta.reshape(len(delta), -1)
        out[k] = dict(
            relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(b[k])),
            max_absolute=float(np.max(abs(delta))),
            relative_peak=float(np.max(abs(delta)) / np.max(abs(b[k]))),
            component_relative_l2=(
                np.linalg.norm(diff, axis=0)
                / np.maximum(np.linalg.norm(flat, axis=0), 1e-25)
            ).tolist(),
        )
    return out


def receivers(model, n=7, clearance=30.0):
    """Construct the deterministic terrain-following receiver array used by the benchmark."""
    y, x = np.meshgrid(
        np.linspace(-310.3, 309.7, n), np.linspace(-309.1, 310.9, n), indexing="ij"
    )
    xy = np.c_[x.ravel(), y.ravel()]
    h, _ = model.horizons_at(xy)
    return np.c_[xy, h[:, 0] - clearance]


def mapped_field(obs, cells, degree, order, rho=2000.0):
    """Evaluate the requested gravity outputs on mapped quadrature with unchanged physical units."""
    q, w = mapped_quadrature(cells, degree, order)
    return _pack(_evaluate_quadrature(obs, q, w, np.full(len(cells), rho)))


def esa_field(poly, obs, rho):
    """Evaluate the external polyhedral implementation and retain any connectivity-check diagnostic."""
    vendor = ROOT.parent / ".work/polyhedral_reference"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import polyhedral_gravity as pg

    # Input orientation already verified via edge pairing, signed volume, and
    # for star bodies a positive fan decomposition. ESA VERIFY rejected this
    # valid concave fixture; never HEAL it and silently alter its geometry.
    verified = True
    message = None
    try:
        body = pg.Polyhedron(
            (poly.vertices.tolist(), poly.faces.tolist()),
            rho,
            integrity_check=pg.PolyhedronIntegrity.VERIFY,
        )
    except ValueError as exc:
        verified = False
        message = str(exc)
        body = pg.Polyhedron(
            (poly.vertices.tolist(), poly.faces.tolist()),
            rho,
            integrity_check=pg.PolyhedronIntegrity.DISABLE,
        )
    start = time.perf_counter()
    values = pg.evaluate(body, obs.tolist(), parallel=False)
    elapsed = time.perf_counter() - start
    u = np.array([a[0] for a in values])
    g = np.array([a[1] for a in values]) * 1e5
    t = np.zeros((len(obs), 3, 3))
    for index, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        t[:, i, j] = t[:, j, i] = np.array([a[2][index] for a in values]) * 1e9
    return dict(potential_m2_s2=u, gravity_mGal=g, gradient_E=t), dict(
        software="ESA/TUM polyhedral-gravity 3.4.1; Tsoulis analytical formulation",
        url="https://github.com/esa/polyhedral-gravity-model",
        parallel=False,
        evaluation_seconds=elapsed,
        esa_integrity_verify_passed=verified,
        esa_integrity_message=message,
        orientation="Unchanged outward faces; own manifold and signed-volume checks passed",
    )


def polyhedra():
    """Verify fixed convex and concave boundaries against independent polyhedral references."""
    model = TerrainModel()
    obs = receivers(model)
    rows = []
    comparison = []
    storage = {"observations": obs}
    for concave in (False, True):
        name = "concave" if concave else "irregular_convex"
        p, base = irregular_body(concave)
        ref = p.gravity(obs, 2000)
        external, info = esa_field(p, obs, 2000)
        diff = errors(ref, external)
        assert max(v["relative_l2"] for v in diff.values()) < 2e-9
        comparison.append(
            dict(
                shape=name,
                vertices=len(p.vertices),
                triangles=len(p.faces),
                comparison=diff,
                **info,
            )
        )
        storage.update(
            {
                name + "_vertices": p.vertices,
                name + "_faces": p.faces,
                name + "_cells": base,
            }
        )
        for k in KEYS:
            storage[name + "_reference_" + k] = ref[k]
        for refinement in (0, 1):
            cells = (
                base
                if refinement == 0
                else np.concatenate([split_hex(c) for c in base])
            )
            quality = mesh_quality(cells)
            assert abs(quality["volume_m3"] / p.volume - 1) < 1e-10
            for order in (2, 4, 6, 8):
                start = time.perf_counter()
                got = gravity(obs, cells, 2000, order=order, check=False)
                row = dict(
                    shape=name,
                    refinement=refinement,
                    order=order,
                    cells=len(cells),
                    quadrature_points=len(cells) * order**3,
                    seconds=time.perf_counter() - start,
                    geometry_volume_relative_error=abs(
                        quality["volume_m3"] / p.volume - 1
                    ),
                    errors=errors(got, ref),
                )
                rows.append(row)
                print(
                    "poly",
                    name,
                    len(cells),
                    order,
                    row["errors"]["gradient_E"]["relative_l2"],
                    flush=True,
                )
    # A controlled distortion experiment: exact same external polyhedron.
    p, cells = irregular_body(False)
    ref = p.gravity(obs, 2000)
    distortion = []
    for amplitude in (0.0, 0.01, 0.025, 0.04, 0.05, 0.10, 0.20, 0.35):
        try:
            c, quality = perturb_interior(cells, amplitude)
        except ValueError as exc:
            distortion.append(dict(amplitude=amplitude, rejected=True, reason=str(exc)))
            continue
        for order in (2, 4, 6, 8):
            start = time.perf_counter()
            got = gravity(obs, c, 2000, order=order, check=False)
            distortion.append(
                dict(
                    amplitude=amplitude,
                    rejected=False,
                    order=order,
                    quality=quality,
                    seconds=time.perf_counter() - start,
                    errors=errors(got, ref),
                )
            )
    np.savez_compressed(OUT / "polyhedra.npz", **storage)
    save(
        "polyhedra.json",
        dict(external_comparison=comparison, integration=rows, distortion=distortion),
    )


def curved():
    """Separate smooth-boundary geometry error from quadrature and interior-parameter effects."""
    model = TerrainModel()
    obs = receivers(model)
    centre = np.array([10.0, -15.0, 180.0])
    rows = []
    rot = Rotation.from_euler("xyz", [23, 31, 17], degrees=True).as_matrix()
    storage = {"observations": obs}
    for name, axes, rotation in [
        ("sphere", np.array([100.0, 100.0, 100.0]), np.eye(3)),
        ("tilted_ellipsoid", np.array([125.0, 80.0, 48.0]), rot),
    ]:
        ref = (
            sphere_gravity(obs, centre, 100.0, 2000)
            if name == "sphere"
            else ellipsoid_gravity(obs, centre, axes, 2000, rotation)
        )
        volume = 4 * np.pi / 3 * np.prod(axes)
        for k in KEYS:
            storage[name + "_reference_" + k] = ref[k]
        for n in (4, 6, 8):
            for degree in (1, 2):
                cells = curved_mesh(n, degree, axes, centre, rotation)
                quality = mapped_quality(cells, degree)
                start = time.perf_counter()
                got = mapped_field(obs, cells, degree, 6)
                elapsed = time.perf_counter() - start
                selected = np.arange(0, len(obs), 8)
                high = mapped_field(obs[selected], cells, degree, 10)
                qdiff = errors({k: v[selected] for k, v in got.items()}, high)
                row = dict(
                    shape=name,
                    n=n,
                    degree=degree,
                    cells=len(cells),
                    nodes_per_cell=cells.shape[1],
                    order=6,
                    quadrature_points=len(cells) * 6**3,
                    seconds=elapsed,
                    quality=quality,
                    volume_relative_error=abs(quality["volume_m3"] / volume - 1),
                    errors=errors(got, ref),
                    q6_q10_selected=qdiff,
                )
                rows.append(row)
                for k in KEYS:
                    storage[f"{name}_n{n}_p{degree}_{k}"] = got[k]
                if n == 4:
                    storage[f"{name}_p{degree}_cells"] = cells
                print(
                    "curved",
                    name,
                    n,
                    degree,
                    row["errors"]["gradient_E"]["relative_l2"],
                    flush=True,
                )
    # Same Q2 exterior, different internal cube width / radial node placement.
    # Receivers at radius 120 m: 20 m outside the true sphere. The high-order
    # common reference represents the Q2 body, not the exact sphere.
    phi = np.linspace(0.17, 2 * np.pi + 0.17, 12, endpoint=False)
    directions = np.c_[
        np.cos(phi) * 0.82, np.sin(phi) * 0.82, np.full(12, -np.sqrt(1 - 0.82**2))
    ]
    probes = centre + 120 * directions
    base = curved_mesh(4, 2, centre=centre)
    ref = mapped_field(probes, base, 2, 16)
    high = mapped_field(probes, base, 2, 22)
    reference_check = errors(ref, high)
    assert max(a["relative_l2"] for a in reference_check.values()) < 1e-7
    controls = []
    for inner, power in itertools.product((0.25, 0.45, 0.55), (0.7, 1.0, 1.7)):
        cells = curved_mesh(4, 2, centre=centre, inner_ratio=inner, radial_power=power)
        try:
            quality = mapped_quality(cells, 2)
        except ValueError as exc:
            controls.append(
                dict(
                    inner_ratio=inner,
                    radial_power=power,
                    rejected=True,
                    reason=str(exc),
                )
            )
            continue
        for order in (3, 5, 7):
            start = time.perf_counter()
            got = mapped_field(probes, cells, 2, order)
            controls.append(
                dict(
                    inner_ratio=inner,
                    radial_power=power,
                    rejected=False,
                    order=order,
                    seconds=time.perf_counter() - start,
                    quality=quality,
                    integration_difference=errors(got, high),
                )
            )
    np.savez_compressed(OUT / "curved.npz", **storage, parameter_observations=probes)
    save(
        "curved.json",
        dict(
            refinement=rows,
            controls=controls,
            control_reference_q16_q22=reference_check,
            geometry="Central cube plus six radial blocks; Q1 and Q2 use identical continuous mappings",
            ellipsoid_reference="Independent 1-D ellipsoidal integral, epsabs=epsrel=2e-12; checked against sphere and spatial derivatives",
        ),
    )


def terrain():
    """Compare fitted terrain cells and sampled-fraction prisms against a common reference."""
    model = TerrainModel()
    obs = receivers(model)
    ref = model.gravity(obs)
    rows = []
    external_rows = []
    storage = {}
    for i, p in enumerate(model.references):
        ext, info = esa_field(p, obs[::8], model.densities[i])
        own = p.gravity(obs[::8], model.densities[i])
        err = errors(own, ext)
        assert max(a["relative_l2"] for a in err.values()) < 2e-9
        external_rows.append(dict(region=i, comparison=err, **info))
    for layers, growth in ((1, 1.0), (2, 1.0), (2, 2.0), (2, 4.0), (4, 1.0)):
        cells, reg = model.mesh(layers, growth)
        quality = mesh_quality(cells)
        for order in ((3, 5, 7, 9, 11) if layers == 1 else (3, 5, 7)):
            start = time.perf_counter()
            got = gravity(obs, cells, model.densities[reg], order=order, check=False)
            row = dict(
                layers_per_geologic_block=layers,
                growth=growth,
                order=order,
                cells=len(cells),
                quadrature_points=len(cells) * order**3,
                seconds=time.perf_counter() - start,
                quality=quality,
                errors=errors(got, ref),
            )
            rows.append(row)
            print(
                "terrain",
                layers,
                growth,
                order,
                row["errors"]["gradient_E"]["relative_l2"],
                flush=True,
            )
            for key in KEYS:
                storage[f"bodyfit_l{layers}_r{growth:g}_q{order}_{key}"] = got[key]
    voxel_rows = []
    for n in (12, 24, 36):
        for samples in (1, 4):
            start = time.perf_counter()
            bounds, rho, meta = voxels(model, n, samples)
            setup = time.perf_counter() - start
            start = time.perf_counter()
            got = prism_sum(obs, bounds, rho)
            elapsed = time.perf_counter() - start
            row = dict(
                n=n,
                setup_seconds=setup,
                seconds=elapsed,
                errors=errors(got, ref),
                **meta,
            )
            voxel_rows.append(row)
            print(
                "voxel",
                n,
                samples,
                row["errors"]["gradient_E"]["relative_l2"],
                flush=True,
            )
            for key in KEYS:
                storage[f"voxel_n{n}_f{samples}_{key}"] = got[key]
    cells, region = model.mesh()
    np.savez_compressed(
        OUT / "terrain.npz",
        observations=obs,
        cells=cells,
        region=region,
        density=model.densities[region],
        xy=model.xy,
        triangles=model.triangles,
        horizons=model.horizons,
        **{"reference_" + k: v for k, v in ref.items()},
        **storage,
    )
    maps = {f"reference_{k}": v for k, v in ref.items()}
    for key in KEYS:
        for order in (9, 11):
            maps[f"bodyfit_q{order}_{key}"] = storage[f"bodyfit_l1_r1_q{order}_{key}"]
        maps["voxel_n36_f4_" + key] = storage["voxel_n36_f4_" + key]
    np.savez_compressed(OUT / "comparison_maps.npz", observations=obs, **maps)
    save(
        "terrain.json",
        dict(
            bodyfit=rows,
            voxel=voxel_rows,
            external_comparison=external_rows,
            geometry="Fixed piecewise-planar terrain and folded interfaces; same physical model for all refinements",
            voxel_method="Exact rectangular-prism fields, centre assignment and 4x4x4 sampled volume fractions; fractions approximate",
            true_signed_mass_kg=float(
                sum(p.volume * rho for p, rho in zip(model.references, model.densities))
            ),
        ),
    )


def near_field():
    """Check close-receiver quadrature against an independent analytic reference."""
    poly, cells = irregular_body(False)
    tri = poly.vertices[poly.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    selected = np.array([0, 3, 7, 11])
    heights = np.array([2.0, 10.0, 30.0, 80.0])
    obs = (
        tri[selected].mean(axis=1)[:, None]
        + normal[selected, None] * heights[None, :, None]
    ).reshape(-1, 3)
    ref = poly.gravity(obs, 2000)
    ext, info = esa_field(poly, obs, 2000)
    err = errors(ref, ext)
    assert max(v["relative_l2"] for v in err.values()) < 1e-8
    rows = []
    for order in (2, 4, 6, 8, 12, 18):
        start = time.perf_counter()
        got = gravity(obs, cells, 2000, order=order, check=False)
        rows.append(
            dict(
                order=order,
                seconds=time.perf_counter() - start,
                errors=errors(got, ref),
                max_tensor_error_by_distance_E=np.max(
                    abs(got["gradient_E"] - ref["gradient_E"]).reshape(4, 4, 3, 3),
                    axis=(0, 2, 3),
                ).tolist(),
            )
        )
    # Four independent near-face points, not an entire expensive survey.
    selected_obs = obs[::4]
    selected_ref = {k: v[::4] for k, v in ref.items()}
    start = time.perf_counter()
    ad, stats = adaptive_gravity(selected_obs, cells, 2000, atol=(2e-9, 2e-5, 2e-3))
    adaptive = dict(
        seconds=time.perf_counter() - start, errors=errors(ad, selected_ref), **stats
    )
    for key, limit in zip(KEYS, (2e-9, 2e-5, 2e-3)):
        assert adaptive["errors"][key]["max_absolute"] < limit
    save(
        "near_field.json",
        dict(
            distances_m=heights.tolist(),
            fixed_order=rows,
            adaptive=adaptive,
            external_comparison=err,
            external_info=info,
        ),
    )
    np.savez_compressed(
        OUT / "near_field.npz",
        observations=obs,
        **{"reference_" + k: v for k, v in ref.items()},
    )


def main():
    """Run the documented module workflow and write its designated output files."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["all", "polyhedra", "curved", "terrain", "near_field"],
        default="all",
    )
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    stages = (
        ["polyhedra", "curved", "terrain", "near_field"]
        if args.stage == "all"
        else [args.stage]
    )
    for name in stages:
        save("status_" + name + ".json", dict(complete=False))
        tic = time.perf_counter()
        globals()[name]()
        save(
            "status_" + name + ".json",
            dict(complete=True, seconds=time.perf_counter() - tic),
        )
    save(
        "run_" + args.stage + ".json",
        dict(
            complete=True,
            seconds=time.perf_counter() - start,
            python=platform.python_version(),
            numpy=np.__version__,
            platform=platform.platform(),
            timing_note="Single process; measured runs, not optimized cross-language performance claims",
        ),
    )


if __name__ == "__main__":
    main()
