"""Reproducible forward-only experiments, gravity first, then magnetic mechanisms.

Run from workspace root: .venv/Scripts/python.exe -m gravity_bodyfit.forward_experiments
No inversion and no simulated measurements presented as field data.

Original complete forward campaign. Running this module writes numerical results and diagnostic figures under results_forward.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .forward import (
    gravity,
    magnetics,
    magnetics_many,
    total_field,
    adaptive_gravity,
    VERSION,
    PAIRS,
)
from .forward_mesh import dual_complex_mesh, sphere_mesh, mesh_quality, FACES
from .forward_references import prism, sphere_gravity, sphere_magnetization, dipole
from .magnetization import susceptibility, demag_operator, solve_magnetization
from .kernels import quadrature
from .test_forward import box

OUT = Path(__file__).parent / "results_forward"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 155,
        "figure.dpi": 110,
    }
)
B0 = 50000 * np.array([0.45, 0.15, np.sqrt(1 - 0.45**2 - 0.15**2)])


def save(name, value):
    """Write the result record in the module output directory."""
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def relative(a, b):
    """Calculate a global relative norm using the reference-field norm."""
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def errors(a, b):
    """Return relative global norms and maximum absolute component errors for matching field dictionaries."""
    return {
        k: dict(
            relative_l2=relative(a[k], b[k]),
            max_absolute=float(np.max(abs(a[k] - b[k]))),
        )
        for k in a
    }


def component_map(obs, result, magnetic, filename, title):
    names = (
        ["phi (A)", "Bx (nT)", "By (nT)", "Bz (nT)"]
        if magnetic
        else ["U (m2/s2)", "gx (mGal)", "gy (mGal)", "gz (mGal)"]
    )
    p, v, t = list(result.values())
    names += [
        ("B" if magnetic else "T")
        + "xyz"[i]
        + "xyz"[j]
        + (" (nT/m)" if magnetic else " (E)")
        for i, j in PAIRS
    ]
    arrays = [p] + [v[:, k] for k in range(3)] + [t[:, i, j] for i, j in PAIRS]
    n = int(np.sqrt(len(obs)))
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), layout="constrained")
    for ax, a, name in zip(axes.ravel(), arrays, names):
        im = ax.pcolormesh(
            obs[:, 0].reshape(n, n),
            obs[:, 1].reshape(n, n),
            a.reshape(n, n),
            shading="auto",
            cmap="RdBu_r",
        )
        ax.set(title=name, xlabel="x (m)", ylabel="y (m)", aspect="equal")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(title)
    fig.savefig(OUT / filename)
    plt.close(fig)


def geometry_figure(nodes, cells, region, density):
    fig = plt.figure(figsize=(13, 5), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    for k, color, alpha in (
        (0, "#2d8fba", 0.8),
        (3, "#64748b", 0.45),
        (5, "#64748b", 0.45),
    ):
        a = nodes[k]
        ax.plot_wireframe(
            a[..., 0], a[..., 1], a[..., 2], color=color, linewidth=0.55, alpha=alpha
        )
    # Draw only exterior faces of the lens, not internal duplicate faces.
    faces = {}
    for c in cells[region == 2]:
        for face in c[FACES]:
            key = tuple(sorted(tuple(v) for v in np.round(face, 7)))
            if key in faces:
                faces[key] = None
            else:
                faces[key] = face
    poly = Poly3DCollection(
        [v for v in faces.values() if v is not None],
        facecolor="#ed8d37",
        alpha=0.9,
        edgecolor="#9a4a16",
        linewidth=0.3,
    )
    ax.add_collection3d(poly)
    ax.set(
        xlim=(-420, 420),
        ylim=(-420, 420),
        zlim=(430, -100),
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z down (m)",
        title="Terrain + folded interfaces + warped buried lens",
    )
    ax.view_init(22, -59)
    ax.set_box_aspect((1, 1, 0.7))
    ax = fig.add_subplot(122)
    n = nodes.shape[1] - 1
    j = n // 2
    cc = cells.reshape(8, n, n, 8, 3)[:, j]
    rho = density.reshape(8, n, n)[:, j]
    pc = PolyCollection(
        cc[:, :, FACES[2]][..., [0, 2]].reshape(-1, 4, 2),
        array=rho.ravel(),
        cmap="viridis",
        edgecolor="white",
        linewidth=0.3,
    )
    ax.add_collection(pc)
    ax.autoscale()
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set(
        title="Conforming mesh slice (projected onto x-z)",
        xlabel="x (m)",
        ylabel="z down (m)",
    )
    fig.colorbar(pc, ax=ax, label="Density contrast (kg/m3)")
    fig.savefig(OUT / "geometry.png")
    plt.close(fig)


def gravity_benchmarks():
    """Run the original gravity reference and near-field verification cases."""
    print("Gravity: exact prism, near field, curved geometry convergence", flush=True)
    bounds = ((-100, 100), (-100, 100), (100, 300))
    c = box(bounds)
    rho = 2000.0
    o = np.array([[13.0, 17.0, -40.0], [-210, 35, -10], [190, 230, 11]])
    a = gravity(o, c, rho, order=18)
    reference = prism(o, bounds, rho)
    analytic = errors(a, reference)
    assert max(v["relative_l2"] for v in analytic.values()) < 1e-9
    heights = np.array([2.0, 5.0, 20.0, 60.0])
    near = np.c_[np.full(4, 13.0), np.full(4, 17.0), 100 - heights]
    ref = prism(near, bounds, rho)
    study = []
    for order in (2, 4, 6, 10, 16, 24):
        start = time.perf_counter()
        value = gravity(near, c, rho, order=order)
        study.append(
            dict(
                order=order,
                seconds=time.perf_counter() - start,
                errors=errors(value, ref),
                gzz_error_E=abs(
                    value["gradient_E"][:, 2, 2] - ref["gradient_E"][:, 2, 2]
                ).tolist(),
            )
        )
    start = time.perf_counter()
    ad, stats = adaptive_gravity(near, c, rho, atol=(2e-9, 2e-5, 2e-3))
    adaptive = dict(
        seconds=time.perf_counter() - start, errors=errors(ad, ref), **stats
    )
    assert adaptive["errors"]["potential_m2_s2"]["max_absolute"] < 2e-9
    assert adaptive["errors"]["gravity_mGal"]["max_absolute"] < 2e-5
    assert adaptive["errors"]["gradient_E"]["max_absolute"] < 2e-3
    sphere = []
    centre = np.array([0, 0, 220.0])
    radius = 100.0
    obs = np.array(
        [[13, 17, 0], [-130, 37, -10], [125, 85, -25], [30, -135, 10]], float
    )
    exact = sphere_gravity(obs, centre, radius, rho)
    for n in (4, 8, 16):
        _, cells = sphere_mesh(n, radius, centre)
        start = time.perf_counter()
        r = gravity(obs, cells, rho, order=6)
        _, w = quadrature(cells, 3)
        sphere.append(
            dict(
                n=n,
                cells=len(cells),
                seconds=time.perf_counter() - start,
                volume_ratio=float(w.sum() / (4 * np.pi / 3 * radius**3)),
                errors=errors(r, exact),
            )
        )
    for key in exact:
        assert (
            sphere[-1]["errors"][key]["relative_l2"]
            < sphere[0]["errors"][key]["relative_l2"]
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for row in study:
        axes[0].loglog(heights, row["gzz_error_E"], "o-", label=f"q={row['order']}")
    axes[0].loglog(
        heights,
        abs(ad["gradient_E"][:, 2, 2] - ref["gradient_E"][:, 2, 2]),
        "k*-",
        label="adaptive 3/5/7 + subdivision",
    )
    axes[0].set(
        xlabel="Distance above prism (m)",
        ylabel="Absolute Tzz error (E)",
        title="Near-field integration: same exact prism",
    )
    axes[0].legend(fontsize=7)
    for key in exact:
        axes[1].loglog(
            [r["cells"] for r in sphere],
            [r["errors"][key]["relative_l2"] for r in sphere],
            "o-",
            label=key,
        )
    axes[1].set(
        xlabel="Number of body-fitted cells",
        ylabel="Relative L2 error",
        title="Sphere: geometric boundary convergence",
    )
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "gravity_validation.png")
    plt.close(fig)
    result = dict(
        prism=analytic,
        near_heights_m=heights.tolist(),
        fixed_order=study,
        adaptive=adaptive,
        sphere=sphere,
    )
    save("gravity_validation.json", result)
    return result


def gravity_dual():
    """Compute gravity on the terrain and buried-interface demonstration model."""
    print("Gravity: dual-complex model and all output components", flush=True)
    nodes, cells, region, surface = dual_complex_mesh(12)
    density = np.array([350.0, -120.0, 1600.0, 220.0])[region]
    xy = np.linspace(-360, 360, 23)
    y, x = np.meshgrid(xy, xy, indexing="ij")
    obs = np.c_[x.ravel(), y.ravel(), (surface(x, y) - 35).ravel()]
    runs = {}
    times = {}
    for order in (3, 5, 7):
        start = time.perf_counter()
        runs[order] = gravity(obs, cells, density, order=order)
        times[str(order)] = time.perf_counter() - start
    conv = {str(k): errors(runs[k], runs[7]) for k in (3, 5)}
    # An independent higher-order check at selected receivers; not truth of the
    # continuous geology. Geometry refinement is assessed separately below.
    ii = np.arange(0, len(obs), 53)
    high = gravity(obs[ii], cells, density, order=11)
    high_error = errors({k: v[ii] for k, v in runs[7].items()}, high)
    assert max(v["relative_l2"] for v in high_error.values()) < 2e-4
    profile = np.c_[np.linspace(-350, 350, 41), np.zeros(41), np.zeros(41)]
    profile[:, 2] = surface(profile[:, 0], profile[:, 1]) - 35
    geometric = []
    profile_runs = {}
    for n in (8, 12, 16):
        _, c, r, _ = dual_complex_mesh(n)
        values = gravity(
            profile, c, np.array([350.0, -120.0, 1600.0, 220.0])[r], order=9
        )
        profile_runs[n] = values
        geometric.append(dict(n=n, cells=len(c), quality=mesh_quality(c)))
    for row in geometric[:-1]:
        row["difference_to_n16"] = errors(profile_runs[row["n"]], profile_runs[16])
    component_map(
        obs,
        runs[7],
        False,
        "gravity_components.png",
        "Gravity on a flight surface 35 m above rugged terrain",
    )
    geometry_figure(nodes, cells, region, density)
    np.savez_compressed(
        OUT / "gravity_dual.npz",
        nodes=nodes,
        cells=cells,
        region=region,
        density_kg_m3=density,
        observations_m=obs,
        **runs[7],
        profile_observations_m=profile,
        **{
            f"profile_n{n}_{k}": v
            for n, a in profile_runs.items()
            for k, v in a.items()
        },
    )
    result = dict(
        quality=mesh_quality(cells),
        observations=len(obs),
        density_by_region=[350, -120, 1600, 220],
        seconds=times,
        quadrature_difference_to_q7=conv,
        q7_vs_q11_selected_receivers=high_error,
        geometric_refinement=geometric,
        max_trace_E=float(
            np.max(abs(np.trace(runs[7]["gradient_E"], axis1=1, axis2=2)))
        ),
    )
    save("gravity_dual.json", result)
    return result


def magnetic_sphere():
    """Verify induced, remanent and self-demagnetizing sphere responses."""
    print(
        "Magnetic: self-demag + remanence + rotated anisotropy vs analytic sphere",
        flush=True,
    )
    chi = susceptibility([0.3, 1.2, 2.1], [20, 35, -25])
    mr = np.array([12.0, -18.0, 6.0])
    centre = np.array([0, 0, 220.0])
    radius = 100.0
    exact_m = sphere_magnetization(chi, B0, mr)
    obs = np.array(
        [[13, 17, 0], [-130, 37, -10], [125, 85, -25], [30, -135, 10]], float
    )
    exact_b = dipole(obs, centre, exact_m * 4 * np.pi / 3 * radius**3)
    rows = []
    for n in (4, 6, 8):
        _, cells = sphere_mesh(n, radius, centre)
        d, assembly = demag_operator(cells, order=10)
        m, info = solve_magnetization(cells, chi, B0, mr, operator=d)
        _, w = quadrature(cells, 3)
        vol = w.sum(axis=1)
        mean = np.sum(m * vol[:, None], axis=0) / vol.sum()
        field = magnetics(obs, cells, m, order=7)
        rows.append(
            dict(
                n=n,
                cells=len(cells),
                assembly=assembly,
                solver=info,
                mean_M_A_m=mean.tolist(),
                mean_M_relative_error=relative(mean, exact_m),
                M_volume_rms_relative=float(
                    np.sqrt(
                        np.sum(vol * np.sum((m - exact_m) ** 2, axis=1)) / vol.sum()
                    )
                    / np.linalg.norm(exact_m)
                ),
                field_relative_error=relative(field["field_nT"], exact_b["field_nT"]),
                potential_relative_error=relative(
                    field["potential_A"], exact_b["potential_A"]
                ),
            )
        )
        print(
            " sphere",
            n,
            "M error",
            rows[-1]["mean_M_relative_error"],
            "B error",
            rows[-1]["field_relative_error"],
            flush=True,
        )
    assert rows[-1]["field_relative_error"] < rows[0]["field_relative_error"]
    assert rows[-1]["mean_M_relative_error"] < 0.05
    save(
        "magnetic_sphere.json",
        dict(
            analytic_M_A_m=exact_m.tolist(),
            susceptibility_tensor=chi.tolist(),
            remanence_A_m=mr.tolist(),
            background_nT=B0.tolist(),
            refinement=rows,
        ),
    )
    return rows


def magnetic_dual():
    """Evaluate seven magnetic material scenarios on one fitted terrain geometry."""
    print("Magnetic: mechanisms separately, then their combined action", flush=True)
    nodes, all_cells, all_region, surface = dual_complex_mesh(8)
    active = (all_region == 0) | (all_region == 2)
    cells = all_cells[active]
    region = all_region[active]
    n = len(cells)
    lens = region == 2
    chi_weak = np.where(lens, 0.03, 0.015)
    chi_strong = np.where(lens, 1.2, 0.015)
    chi_anis = chi_strong[:, None, None] * np.eye(3)
    chi_anis[lens] = susceptibility([0.3, 1.2, 2.1], [20, 35, -25])
    mr = np.zeros((n, 3))
    mr[lens] = [12.0, -18.0, 6.0]
    d, assembly = demag_operator(cells, order=12)
    d8, assembly8 = demag_operator(cells, order=8)
    xy = np.linspace(-360, 360, 23)
    y, x = np.meshgrid(xy, xy, indexing="ij")
    obs = np.c_[x.ravel(), y.ravel(), (surface(x, y) - 35).ravel()]
    cases = [
        ("weak_induced", chi_weak, (0, 0, 0), False),
        ("weak_with_remanence", chi_weak, mr, False),
        ("strong_no_demag", chi_strong, (0, 0, 0), False),
        ("strong_self_demag", chi_strong, (0, 0, 0), True),
        ("anisotropic_no_demag", chi_anis, (0, 0, 0), False),
        ("anisotropic_self_demag", chi_anis, (0, 0, 0), True),
        ("combined", chi_anis, mr, True),
    ]
    results = {}
    arrays = {}
    totals = {}
    models = []
    solvers = []
    for name, chi, rem, enabled in cases:
        m, solver = solve_magnetization(cells, chi, B0, rem, demag=enabled, operator=d)
        models.append(m)
        solvers.append(solver)
    start = time.perf_counter()
    shared = magnetics_many(obs, cells, np.array(models), order=11)
    shared_seconds = time.perf_counter() - start
    for case_index, (name, chi, rem, enabled) in enumerate(cases):
        m = models[case_index]
        solver = solvers[case_index]
        response = {k: v[case_index] for k, v in shared.items()}
        t = total_field(response["field_nT"], B0)
        totals[name] = t
        arrays.update({f"{name}_{k}": v for k, v in response.items()})
        arrays[f"{name}_M_A_m"] = m
        arrays.update({f"{name}_{k}": v for k, v in t.items()})
        results[name] = dict(
            solver=solver,
            max_M_A_m=float(np.linalg.norm(m, axis=1).max()),
            max_abs_exact_T_nT=float(np.max(abs(t["exact_nT"]))),
            max_projection_error_nT=float(np.max(abs(t["projection_error_nT"]))),
            projection_error_relative_to_peak=float(
                np.max(abs(t["projection_error_nT"]))
                / max(np.max(abs(t["exact_nT"])), 1e-30)
            ),
            max_gradient_trace_nT_m=float(
                np.max(abs(np.trace(response["gradient_nT_m"], axis1=1, axis2=2)))
            ),
        )
        if name == "combined":
            component_map(
                obs,
                response,
                True,
                "magnetic_components.png",
                "Combined anisotropy + remanence + self-demagnetization",
            )
            m8, _ = solve_magnetization(cells, chi, B0, rem, operator=d8)
            selected = np.arange(0, len(obs), 53)
            reference = magnetics(obs[selected], cells, m, order=15)
            results[name]["q11_vs_q15_selected_receivers"] = errors(
                {k: v[selected] for k, v in response.items()}, reference
            )
            results[name]["M_surface_q8_vs_q12_relative"] = relative(m8, m)
            assert (
                max(
                    v["relative_l2"]
                    for v in results[name]["q11_vs_q15_selected_receivers"].values()
                )
                < 1e-3
            )
        print(
            " ",
            name,
            "T peak",
            results[name]["max_abs_exact_T_nT"],
            "projection error",
            results[name]["max_projection_error_nT"],
            flush=True,
        )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    for ax, (name, t) in zip(axes.ravel(), totals.items()):
        im = ax.pcolormesh(
            x, y, t["exact_nT"].reshape(x.shape), shading="auto", cmap="RdBu_r"
        )
        ax.set(
            title=name.replace("_", " "), xlabel="x (m)", ylabel="y (m)", aspect="equal"
        )
        fig.colorbar(im, ax=ax, label="Exact delta T (nT)", shrink=0.8)
    im = axes.ravel()[-1].pcolormesh(
        x,
        y,
        totals["combined"]["projection_error_nT"].reshape(x.shape),
        shading="auto",
        cmap="magma",
    )
    axes.ravel()[-1].set(
        title="Combined: exact - linear projection",
        xlabel="x (m)",
        ylabel="y (m)",
        aspect="equal",
    )
    fig.colorbar(im, ax=axes.ravel()[-1], label="nT", shrink=0.8)
    fig.savefig(OUT / "magnetic_scenarios.png")
    plt.close(fig)
    # A directional sweep exposes projection error, including near-zero linear
    # predictions. Relative errors are normalized to |B0|, not divided by zero T.
    f = B0 / np.linalg.norm(B0)
    u = np.cross(f, [0, 0, 1])
    u /= np.linalg.norm(u)
    angles = np.linspace(0, 180, 181)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    sweep = {}
    for ratio in (0.01, 0.1, 0.5):
        a = (
            np.linalg.norm(B0)
            * ratio
            * (
                np.cos(np.deg2rad(angles))[:, None] * f
                + np.sin(np.deg2rad(angles))[:, None] * u
            )
        )
        t = total_field(a, B0)
        sweep[str(ratio)] = float(np.max(t["projection_error_nT"]))
        ax.plot(angles, t["projection_error_nT"], label=f"|Ba| / |B0| = {ratio}")
    ax.set(
        xlabel="Angle between Ba and B0 (degrees)",
        ylabel="Exact minus linear delta T (nT)",
        title="Total-field projection error",
    )
    ax.legend()
    fig.savefig(OUT / "total_field_error.png")
    plt.close(fig)
    np.savez_compressed(
        OUT / "magnetic_dual.npz",
        nodes=nodes,
        cells=cells,
        region=region,
        observations_m=obs,
        background_nT=B0,
        chi_anisotropic=chi_anis,
        remanence_A_m=mr,
        **arrays,
    )
    result = dict(
        active_cells=n,
        total_geometry_cells=len(all_cells),
        observations=len(obs),
        quality=mesh_quality(cells),
        shared_external_forward_seconds=shared_seconds,
        external_order=11,
        background_nT=B0.tolist(),
        assembly=assembly,
        assembly_q8=assembly8,
        cases=results,
        paired_peak_differences_nT={
            "remanence_at_fixed_weak_chi": float(
                np.max(
                    abs(
                        totals["weak_with_remanence"]["exact_nT"]
                        - totals["weak_induced"]["exact_nT"]
                    )
                )
            ),
            "demag_at_fixed_strong_chi": float(
                np.max(
                    abs(
                        totals["strong_self_demag"]["exact_nT"]
                        - totals["strong_no_demag"]["exact_nT"]
                    )
                )
            ),
            "anisotropy_at_fixed_mean_chi_no_demag": float(
                np.max(
                    abs(
                        totals["anisotropic_no_demag"]["exact_nT"]
                        - totals["strong_no_demag"]["exact_nT"]
                    )
                )
            ),
        },
        directional_sweep_max_projection_error_nT=sweep,
    )
    save("magnetic_dual.json", result)
    return result


def main():
    """Run the documented module workflow and write its designated output files."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["gravity", "magnetic", "all"], default="all"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    common = dict(
        version=VERSION,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        date=__import__("datetime").date.today().isoformat(),
        coordinates="x,y horizontal; z down; metres",
        data="deterministic synthetic models; no original field measurements",
    )
    stages = ("gravity", "magnetic") if args.stage == "all" else (args.stage,)
    for stage in stages:
        began = time.perf_counter()
        save(
            f"run_{stage}.json",
            dict(**common, stage=stage, all_experiment_assertions_passed=False),
        )
        if stage == "gravity":
            gravity_benchmarks()
            gravity_dual()
        else:
            magnetic_sphere()
            magnetic_dual()
        save(
            f"run_{stage}.json",
            dict(
                **common,
                stage=stage,
                seconds=time.perf_counter() - began,
                all_experiment_assertions_passed=True,
            ),
        )
    if args.stage == "all":
        save(
            "run_all.json",
            dict(
                **common,
                seconds=time.perf_counter() - start,
                all_experiment_assertions_passed=True,
            ),
        )
    print("Completed", args.stage, "seconds", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
