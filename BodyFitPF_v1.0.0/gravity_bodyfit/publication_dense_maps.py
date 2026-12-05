"""Directly calculate dense terrain maps; keep 49-point timing data unchanged.

Run with ``python -m gravity_bodyfit.publication_dense_maps``. Each receiver
is evaluated independently by the mapped volume sum and analytic references.
No field interpolation is used to create additional observations.

Directly evaluate the 41 by 41 terrain receiver grid. This changes observation sampling while retaining the source mesh and 49-receiver cost benchmark.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import json
import time
from pathlib import Path
import numpy as np
from .accuracy_experiments import receivers, errors, KEYS
from .accuracy_geometry import TerrainModel, voxels
from .forward import gravity
from .polyhedron_reference import prism_sum

OUT = Path(__file__).parent / "results_publication"


def main():
    """Run the documented module workflow and write its designated output files."""
    model = TerrainModel()
    obs = receivers(model, n=41)
    cells, regions = model.mesh()
    density = model.densities[regions]
    bounds, rho, _ = voxels(model, 36, 4)
    chunks = []
    started = time.perf_counter()
    for start in range(0, len(obs), 128):
        points = obs[start : start + 128]
        chunk = {
            "reference": model.gravity(points),
            "bodyfit_q11": gravity(points, cells, density, order=11, check=False),
            "voxel_n36_f4": prism_sum(points, bounds, rho),
        }
        chunks.append(chunk)
        print(
            f"Direct terrain maps: {min(start + 128, len(obs))}/{len(obs)} receivers; "
            f"{time.perf_counter() - started:.1f} s",
            flush=True,
        )
    data = {"observations": obs}
    results = {}
    for method in chunks[0]:
        results[method] = {}
        for key in KEYS:
            a = np.concatenate([chunk[method][key] for chunk in chunks])
            results[method][key] = a
            data[method + "_" + key] = a
    indices = np.unique(np.r_[np.arange(0, len(obs), 105), len(obs) - 1])
    check = gravity(obs[indices], cells, density, order=15, check=False)
    selected = {key: results["bodyfit_q11"][key][indices] for key in KEYS}
    data["check_indices"] = indices
    data.update({"check_q15_" + key: check[key] for key in KEYS})
    report = dict(
        receivers=len(obs),
        grid_shape=[41, 41],
        clearance_m=30,
        cells=len(cells),
        volume_quadrature_order=11,
        voxel_cells=len(bounds),
        voxel_grid_n=36,
        voxel_fraction_samples=4,
        computation="Direct field evaluation at every receiver, without resampling",
        reference="Independent polyhedral gravity on the unchanged terrain geometry",
        benchmark_receivers_unchanged=49,
        errors={
            method: errors(results[method], results["reference"])
            for method in ("bodyfit_q11", "voxel_n36_f4")
        },
        quadrature_check=dict(
            indices=indices.tolist(), order=15, errors=errors(selected, check)
        ),
        elapsed_seconds=time.perf_counter() - started,
    )
    for value in data.values():
        if not np.isfinite(value).all():
            raise RuntimeError("Nonfinite dense map output")
    np.savez_compressed(OUT / "dense_terrain_maps.npz", **data)
    (OUT / "dense_terrain_maps.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
