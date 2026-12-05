"""Regenerate manuscript figures directly from archived numerical arrays.

Plot helpers for archived convergence and cost data. The main entry point delegates to the complete publication figure set.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

from pathlib import Path
import json, string
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .forward_mesh import FACES

ROOT = Path(__file__).parent
OUT = ROOT.parent / "manuscript_gmd_bodyfitpf/figures"
C1 = "#cc6677"
C2 = "#0072b2"
C3 = "#e69f00"


def load(folder, name):
    """Read a previously saved numerical result; no forward calculation is performed."""
    return json.loads((ROOT / folder / name).read_text())


def err(row, key):
    return row["errors"][key]["relative_l2"] * 100


def labels(axes):
    for index, (ax, ch) in enumerate(zip(np.ravel(axes), string.ascii_lowercase)):
        if hasattr(ax, "text2D"):
            ax.get_figure().text(
                index / 3 + 0.01, 0.02, ch + ")", fontsize=9, fontweight="bold"
            )
        else:
            ax.text(
                0.025,
                0.035,
                ch + ")",
                transform=ax.transAxes,
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
            )


def finish(fig, name, axes):
    labels(axes)
    fig.savefig(OUT / (name + ".png"), dpi=320)
    fig.savefig(
        OUT / (name + ".pdf"), metadata={"Author": "", "Creator": "", "Producer": ""}
    )
    plt.close(fig)


def boundary(cells):
    fs = {}
    for cell in cells:
        for face in cell[FACES]:
            key = tuple(sorted(map(tuple, np.round(face, 7))))
            if key in fs:
                del fs[key]
            else:
                fs[key] = face
    return list(fs.values())


def geometry():
    poly = np.load(ROOT / "results_accuracy/polyhedra.npz")
    terrain = np.load(ROOT / "results_accuracy/terrain.npz")
    fig = plt.figure(figsize=(7, 3), layout="constrained")
    axes = []
    for k, name in enumerate(("irregular_convex", "concave")):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        axes.append(ax)
        v = poly[name + "_vertices"]
        fs = boundary(poly[name + "_cells"])
        ax.add_collection3d(
            Poly3DCollection(
                fs, facecolor="#e8bc79", edgecolor="#795937", linewidth=0.35
            )
        )
        ax.auto_scale_xyz(*v.T)
        ax.invert_zaxis()
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(28, 65 if k else -55)
        ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        ax.tick_params(pad=0, labelsize=6)
    ax = fig.add_subplot(133, projection="3d")
    axes.append(ax)
    xy = terrain["xy"]
    tri = terrain["triangles"]
    hh = terrain["horizons"]
    top = np.c_[xy, hh[0]]
    ax.add_collection3d(
        Poly3DCollection(
            top[tri],
            facecolor="#7dbec9",
            edgecolor="#257286",
            linewidth=0.25,
            alpha=0.35,
        )
    )
    ax.add_collection3d(
        Poly3DCollection(
            boundary(terrain["cells"][terrain["region"] == 2]),
            facecolor="#e8a34a",
            edgecolor="#795937",
            linewidth=0.3,
        )
    )
    ax.scatter(*terrain["observations"].T, s=2, color="black")
    ax.set(
        xlim=(-360, 360),
        ylim=(-360, 360),
        zlim=(380, -100),
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z (m)",
    )
    ax.set_box_aspect((1, 1, 0.8))
    ax.view_init(24, -55)
    ax.tick_params(pad=0, labelsize=6)
    for index, a in enumerate(axes):
        for axis in (a.xaxis, a.yaxis, a.zaxis):
            axis.set_major_locator(MaxNLocator(3))
            axis.label.set_size(7)
            axis.labelpad = 0
        a.set_zlabel("")
        a.text2D(
            0.02 if index == 1 else 0.86,
            0.94,
            "z (m)",
            transform=a.transAxes,
            fontsize=7,
        )
    finish(fig, "fig01_geometry", axes)


def gravity_curved():
    rows = load("results_accuracy", "curved.json")["refinement"]
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.8), layout="constrained")
    for row, shape in enumerate(("sphere", "tilted_ellipsoid")):
        for col, key in enumerate(("potential_m2_s2", "gravity_mGal", "gradient_E")):
            ax = axes[row, col]
            for degree, color in ((1, C1), (2, C2)):
                r = [x for x in rows if x["shape"] == shape and x["degree"] == degree]
                ax.loglog(
                    [x["cells"] for x in r],
                    [err(x, key) for x in r],
                    "o-",
                    ms=3,
                    color=color,
                    label=f"Q{degree}",
                )
            ax.set(xlabel="Cells", ylabel="Relative error (%)")
            ax.set_xticks([256, 864, 2048], ["256", "864", "2048"])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(
                    ("Potential", "Gravity", "Gravity gradient")[col], fontsize=9
                )
            if col == 0:
                ax.legend(fontsize=7)
    finish(fig, "fig02_gravity_curved", axes)


def integration():
    p = load("results_accuracy", "polyhedra.json")
    n = load("results_accuracy", "near_field.json")
    c = load("results_accuracy", "curved.json")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4), layout="constrained")
    for name, color in (("irregular_convex", C2), ("concave", C1)):
        rr = [
            r for r in p["integration"] if r["shape"] == name and r["refinement"] == 0
        ]
        axes[0, 0].semilogy(
            [r["order"] for r in rr],
            [err(r, "gradient_E") for r in rr],
            "o-",
            color=color,
            label=name.replace("irregular_", ""),
        )
    axes[0, 0].set(xlabel="Gauss points per axis", ylabel="Gravity gradient error (%)")
    axes[0, 0].legend(fontsize=7)
    for q, color in ((4, C3), (8, C1), (18, C2)):
        r = next(x for x in n["fixed_order"] if x["order"] == q)
        axes[0, 1].loglog(
            n["distances_m"],
            r["max_tensor_error_by_distance_E"],
            "o-",
            color=color,
            ms=3,
            label=f"q={q}",
        )
    near = load("results_publication", "near_field.json")
    axes[0, 1].plot(
        [2],
        [near["errors"]["gradient_E"]["max_absolute"]],
        "k*",
        label="adaptive",
        ms=7,
    )
    axes[0, 1].axhline(0.002, color="gray", ls=":")
    axes[0, 1].set(xlabel="Face distance (m)", ylabel="Maximum component error (E)")
    axes[0, 1].legend(fontsize=7, ncol=2)
    axes[0, 1].set_xticks([2, 10, 30, 80], ["2", "10", "30", "80"])
    axes[0, 1].xaxis.set_minor_formatter(NullFormatter())
    for q, color in ((3, C1), (5, C3), (7, C2)):
        rr = [r for r in c["controls"] if not r["rejected"] and r["order"] == q]
        axes[1, 0].loglog(
            [r["quality"]["max_sampled_jacobian_condition"] for r in rr],
            [
                100 * r["integration_difference"]["gradient_E"]["relative_l2"]
                for r in rr
            ],
            "o",
            ms=4,
            color=color,
            label=f"q={q}",
        )
    axes[1, 0].set(
        xlabel="Maximum sampled Jacobian condition",
        ylabel="Fixed-boundary integration error (%)",
    )
    axes[1, 0].legend(fontsize=7, ncol=3)
    axes[1, 0].set_ylim(bottom=1e-4, top=1.0)
    for q, color in ((2, C1), (4, C3), (6, C2)):
        rr = [r for r in p["distortion"] if not r["rejected"] and r["order"] == q]
        axes[1, 1].semilogy(
            [r["amplitude"] for r in rr],
            [err(r, "gradient_E") for r in rr],
            "o-",
            ms=3,
            color=color,
            label=f"q={q}",
        )
    axes[1, 1].set(
        xlabel="Interior displacement / edge scale", ylabel="Gravity gradient error (%)"
    )
    axes[1, 1].legend(fontsize=7, ncol=3)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    finish(fig, "fig03_integration_controls", axes)


def mag_ellipsoid():
    e = load("results_publication", "ellipsoid.json")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
    for i, key in enumerate(("potential_A", "field_nT", "gradient_nT_m")):
        ax = axes.flat[i]
        for degree, color in ((1, C1), (2, C2)):
            rr = [r for r in e["rows"] if r["degree"] == degree]
            ax.loglog(
                [r["cells"] for r in rr],
                [err(r, key) for r in rr],
                "o-",
                ms=4,
                color=color,
                label=f"Q{degree}, solved M",
            )
            ax.loglog(
                [r["cells"] for r in rr],
                [r["prescribed_M_errors"][key]["relative_l2"] * 100 for r in rr],
                "s--",
                ms=3,
                color=color,
                label=f"Q{degree}, analytic M",
            )
        ax.set(
            xlabel="Cells",
            ylabel="Relative error (%)",
            title=("Magnetic potential", "Magnetic field", "Magnetic gradient")[i],
        )
        ax.grid(alpha=0.2)
        ax.set_xticks([32, 256, 864], ["32", "256", "864"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].legend(fontsize=6.5)
    ax = axes[1, 1]
    for degree, color in ((1, C1), (2, C2)):
        rr = [r for r in e["rows"] if r["degree"] == degree]
        ax.loglog(
            [r["cells"] for r in rr],
            [100 * r["M_volume_rms_relative"] for r in rr],
            "o-",
            ms=4,
            color=color,
            label=f"Q{degree}, volume RMS",
        )
        ax.loglog(
            [r["cells"] for r in rr],
            [100 * r["mean_M_relative"] for r in rr],
            "s--",
            ms=3,
            color=color,
            label=f"Q{degree}, mean",
        )
    ax.set(xlabel="Cells", ylabel="Magnetization error (%)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=6.5)
    ax.set_xticks([32, 256, 864], ["32", "256", "864"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    finish(fig, "fig04_magnetic_ellipsoid", axes)


def poly_mag():
    r = load("results_publication", "polyhedra.json")["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.7), layout="constrained")
    for i, key in enumerate(("potential_A", "field_nT", "gradient_nT_m")):
        for shape, color in (("convex", C2), ("concave", C1)):
            rr = [x for x in r if x["shape"] == shape]
            axes[i].semilogy(
                [x["order"] for x in rr],
                [err(x, key) for x in rr],
                "o-",
                ms=3,
                color=color,
                label=shape,
            )
        axes[i].set(
            xlabel="Gauss points per axis",
            ylabel="Relative error (%)",
            title=("Magnetic potential", "Magnetic field", "Magnetic gradient")[i],
        )
        axes[i].grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    finish(fig, "fig05_magnetic_polyhedra", axes)


def terrain():
    """Compare fitted terrain cells and sampled-fraction prisms against a common reference."""
    z = np.load(ROOT / "results_accuracy/comparison_maps.npz")
    obs = z["observations"]
    ref = z["reference_gradient_E"][:, 2, 2]
    vals = [
        ref,
        z["bodyfit_q11_gradient_E"][:, 2, 2],
        z["bodyfit_q11_gradient_E"][:, 2, 2] - ref,
        z["voxel_n36_f4_gradient_E"][:, 2, 2] - ref,
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4), layout="constrained")
    for i, (ax, v) in enumerate(zip(axes.flat, vals)):
        lim = np.max(abs(ref)) if i < 2 else np.max(abs(v))
        im = ax.pcolormesh(
            obs[:, 0].reshape(7, 7),
            obs[:, 1].reshape(7, 7),
            v.reshape(7, 7),
            cmap="RdBu_r",
            vmin=-lim,
            vmax=lim,
            shading="nearest",
        )
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("E")
        if i == 2:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((0, 0))
            cb.formatter = fmt
            cb.update_ticks()
        ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    finish(fig, "fig06_terrain", axes)


def magnetic_dual():
    """Evaluate seven magnetic material scenarios on one fitted terrain geometry."""
    z = np.load(ROOT / "results_forward/magnetic_dual.npz")
    obs = z["observations_m"]
    side = int(np.sqrt(len(obs)))
    vals = [
        z["combined_potential_A"],
        z["combined_field_nT"][:, 2],
        z["combined_gradient_nT_m"][:, 2, 2],
        z["combined_exact_nT"],
        z["combined_projection_error_nT"],
        z["combined_exact_nT"] - z["anisotropic_self_demag_exact_nT"],
    ]
    units = ["A", "nT", "nT/m", "nT", "nT", "nT"]
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.9), layout="constrained")
    for ax, v, unit in zip(axes.flat, vals, units):
        lim = max(abs(v))
        im = ax.pcolormesh(
            obs[:, 0].reshape(side, side),
            obs[:, 1].reshape(side, side),
            v.reshape(side, side),
            cmap="RdBu_r",
            vmin=-lim,
            vmax=lim,
            shading="nearest",
        )
        fig.colorbar(im, ax=ax, shrink=0.48, pad=0.025).set_label(unit)
        ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
        ax.tick_params(labelsize=6.5)
    finish(fig, "fig07_magnetic_dual", axes)


def performance():
    b = load("results_publication", "benchmarks.json")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.5), layout="constrained")
    for method, color in (("bodyfit", C2), ("voxel", C1)):
        rr = [
            r
            for r in b["rows"]
            if r["group"] == "terrain"
            and r["method"] == method
            and (method == "bodyfit" or r["fractions"] == 4)
        ]
        for i, y in enumerate(("total_setup_plus_median_seconds", "peak_rss_mb")):
            axes[0, i].loglog(
                [err(r, "gradient_E") for r in rr],
                [r[y] for r in rr],
                "o-",
                ms=4,
                color=color,
                label="Fitted" if method == "bodyfit" else "Prisms",
            )
        for r in rr:
            lab = f"q={r['order']}" if method == "bodyfit" else f"n={r['n']}"
            offset = (-25, 5) if method == "voxel" and r["n"] == 12 else (3, 4)
            axes[0, 0].annotate(
                lab,
                (err(r, "gradient_E"), r["total_setup_plus_median_seconds"]),
                fontsize=6,
                xytext=offset,
                textcoords="offset points",
            )
    axes[0, 0].set(
        xlabel="Gravity gradient error (%)", ylabel="Setup + median evaluation (s)"
    )
    axes[0, 0].margins(y=0.1)
    axes[0, 1].set(
        xlabel="Gravity gradient error (%)", ylabel="Whole-process peak RSS (MB)"
    )
    for physics, color in (("gravity", C2), ("magnetic", C1)):
        rr = [
            r
            for r in b["rows"]
            if r["group"] == "external"
            and r["physics"] == physics
            and r["nobs_axis"] == 7
        ]
        axes[1, 0].loglog(
            [r["cells"] for r in rr],
            [r["median_seconds"] for r in rr],
            "o-",
            ms=4,
            color=color,
            label=physics,
        )
    axes[1, 0].set(
        xlabel="Q2 cells (49 receivers)", ylabel="External evaluation median (s)"
    )
    axes[1, 0].set_ylim(bottom=0.01)
    rr = [r for r in b["rows"] if r["group"] == "demag"]
    ax = axes[1, 1]
    ax.loglog(
        [r["cells"] for r in rr],
        [r["median_seconds"] for r in rr],
        "o-",
        color=C2,
        ms=4,
        label="assembly + solve",
    )
    ax.set(xlabel="Q2 magnetic cells", ylabel="Median time (s)")
    ax2 = ax.twinx()
    ax2.loglog(
        [r["cells"] for r in rr],
        [r["operator_mb"] for r in rr],
        "s--",
        color=C1,
        ms=4,
        label="dense D",
    )
    ax2.set_ylabel("D storage (MB)", color=C1)
    ax.set_xticks([32, 81, 256], ["32", "81", "256"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([2, 5, 10, 30], ["2", "5", "10", "30"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1, 50)
    ax2.set_ylim(0.02, 10)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="best")
    handles, legend_labels = axes[1, 1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1, 1].legend(handles + h2, legend_labels + l2, fontsize=7, loc="upper left")
    finish(fig, "fig08_cost", axes)


def main():
    """Run the documented module workflow and write its designated output files."""
    from .publication_figures_expanded import main as expanded_main

    expanded_main()


if __name__ == "__main__":
    main()
