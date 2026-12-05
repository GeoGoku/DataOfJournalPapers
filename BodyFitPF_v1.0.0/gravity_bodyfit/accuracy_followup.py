"""Idempotent additional orders / distortion controls and saved comparison maps.

The main runner now includes these orders and controls. This script supplements
the first completed run without repeating the already verified full campaign.

Independent follow-up checks for receiver rotations and fixed-boundary mesh perturbations; outputs belong to results_accuracy.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import time
import numpy as np
from .accuracy_experiments import OUT, KEYS, save, errors, receivers
from .accuracy_geometry import TerrainModel, irregular_body, perturb_interior, voxels
from .forward_mesh import mesh_quality
from .forward import gravity
from .polyhedron_reference import prism_sum
from .accuracy_report import load


def main():
    """Run the documented module workflow and write its designated output files."""
    start = time.perf_counter()
    model = TerrainModel()
    obs = receivers(model)
    ref = model.gravity(obs)
    data = load("terrain.json")
    cells, reg = model.mesh()
    quality = mesh_quality(cells)
    storage = {"observations": obs, **{"reference_" + k: v for k, v in ref.items()}}
    for order in (9, 11):
        tic = time.perf_counter()
        got = gravity(obs, cells, model.densities[reg], order=order, check=False)
        row = dict(
            layers_per_geologic_block=1,
            growth=1.0,
            order=order,
            cells=len(cells),
            quadrature_points=len(cells) * order**3,
            seconds=time.perf_counter() - tic,
            quality=quality,
            errors=errors(got, ref),
        )
        data["bodyfit"] = [
            r
            for r in data["bodyfit"]
            if not (r["layers_per_geologic_block"] == 1 and r["order"] == order)
        ] + [row]
        for k in KEYS:
            storage[f"bodyfit_q{order}_{k}"] = got[k]
        print("terrain supplement", order, row["errors"]["gradient_E"], flush=True)
    data["bodyfit"].sort(
        key=lambda r: (r["layers_per_geologic_block"], r["growth"], r["order"])
    )
    save("terrain.json", data)
    bounds, rho, meta = voxels(model, 36, 4)
    got = prism_sum(obs, bounds, rho)
    for k in KEYS:
        storage["voxel_n36_f4_" + k] = got[k]
    np.savez_compressed(OUT / "comparison_maps.npz", **storage)
    data = load("polyhedra.json")
    p, cells = irregular_body()
    ref = p.gravity(obs, 2000)
    for amplitude in (0.01, 0.025, 0.04):
        data["distortion"] = [
            r for r in data["distortion"] if r["amplitude"] != amplitude
        ]
        try:
            c, quality = perturb_interior(cells, amplitude)
        except ValueError as exc:
            data["distortion"].append(
                dict(amplitude=amplitude, rejected=True, reason=str(exc))
            )
            continue
        for order in (2, 4, 6, 8):
            tic = time.perf_counter()
            got = gravity(obs, c, 2000, order=order, check=False)
            data["distortion"].append(
                dict(
                    amplitude=amplitude,
                    rejected=False,
                    order=order,
                    quality=quality,
                    seconds=time.perf_counter() - tic,
                    errors=errors(got, ref),
                )
            )
    data["distortion"].sort(key=lambda r: (r["amplitude"], r.get("order", 0)))
    save("polyhedra.json", data)
    save(
        "run_followup.json",
        dict(
            complete=True,
            seconds=time.perf_counter() - start,
            description="q9/q11 terrain, extra valid distortion amplitudes, and raw comparison maps",
        ),
    )


if __name__ == "__main__":
    main()
