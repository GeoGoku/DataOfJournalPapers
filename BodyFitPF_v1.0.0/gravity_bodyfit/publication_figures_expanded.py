"""Model -> response -> residual -> convergence figures for author review.

Generate all 20 main and 2 appendix figures from archived numerical arrays. Figure labels, frames and colorbar heights are controlled centrally.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

from pathlib import Path
import itertools, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from . import publication_figures as base
from .mapped_geometry import basis, Q2_POINTS, mapped_centres
from .forward_mesh import SIGNS, FACES

ROOT = base.ROOT
OUT = ROOT.parent / "manuscript_gmd_bodyfitpf/figures_expanded"
C1, C2, C3 = base.C1, base.C2, base.C3
RECORD = []
STYLE_AUDIT = []


def aligned_colorbar(fig, ax, mappable, unit):
    """Attach a colorbar whose height follows the actual parent axes box."""
    cax = ax.inset_axes(
        [1.18 if hasattr(ax, "zaxis") else 1.055, 0, 0.045, 1], transform=ax.transAxes
    )
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(unit, labelpad=2, fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))
    cb.formatter = fmt
    cb.locator = MaxNLocator(5)
    cb.update_ticks()
    cb.ax.yaxis.get_offset_text().set_fontsize(6)
    ax._bodyfit_colorbar_axes = cax
    return cb


def save(fig, name, axes):
    """Write the result record in the module output directory."""
    removed_titles = []
    for ax in fig.axes:
        if ax.get_title():
            removed_titles.append(ax.get_title())
        ax.set_title("")
        ax.set_facecolor("white")
        if hasattr(ax, "zaxis"):
            ax.grid(False)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((1, 1, 1, 0))
                axis.pane.set_edgecolor((1, 1, 1, 0))
        else:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.65)
    for ch, ax in zip("abcdefghijklmnopqrstuvwxyz", np.ravel(axes)):
        kw = dict(
            fontsize=9,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1),
        )
        if hasattr(ax, "text2D"):
            y_label = 0.29 if name == "fig02_benchmark_models" and ch == "f" else 0.06
            ax.text2D(0.02, y_label, ch + ")", transform=ax.transAxes, **kw)
        else:
            y_label = (
                0.1
                if ch == "d"
                and name in ("fig07_integration_controls", "fig18_exact_total_field")
                else 0.035
            )
            if name == "fig01_mapping" and ch in ("a", "b"):
                y_label = 0.10
            ax.text(0.025, y_label, ch + ")", transform=ax.transAxes, **kw)
    fig.canvas.draw()
    colorbar_errors = []
    for ax in fig.axes:
        if hasattr(ax, "_bodyfit_colorbar_axes"):
            cbax = ax._bodyfit_colorbar_axes
            colorbar_errors.append(
                abs(ax.get_window_extent().height - cbax.get_window_extent().height)
            )
    if max(colorbar_errors, default=0) > 1e-6:
        raise RuntimeError(f"{name}: mismatched colorbar height")
    STYLE_AUDIT.append(
        dict(
            figure=name,
            subplot_titles_removed=removed_titles,
            colorbar_height_error_pixels=colorbar_errors,
            titles_remaining=[ax.get_title() for ax in fig.axes if ax.get_title()],
        )
    )
    fig.savefig(OUT / (name + ".png"), dpi=320)
    fig.savefig(
        OUT / (name + ".pdf"), metadata={"Author": "", "Creator": "", "Producer": ""}
    )
    RECORD.append(name)
    plt.close(fig)


def spatial(ax, title, limits=None):
    ax.set_title(title, fontsize=9, pad=2)
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.set_zlabel("")
    ax.text2D(0.02, 0.88, "z (m)", transform=ax.transAxes, fontsize=7)
    if limits is not None:
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
    else:
        ax.invert_zaxis()
    ax.set_box_aspect((1, 1, 0.8))
    ax.view_init(25, -55)
    ax.tick_params(pad=0, labelsize=6)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.label.set_size(7)
        axis.labelpad = 0


def hex_surface(ax, cells, color="#e8bc79", alpha=1.0):
    degree = 1 if cells.shape[1] == 8 else 2
    reference = SIGNS if degree == 1 else Q2_POINTS
    faces = {}
    for cell in cells:
        for axis in range(3):
            for sign in (-1, 1):
                idx = np.flatnonzero(reference[:, axis] == sign)
                key = tuple(sorted(map(tuple, np.round(cell[idx], 7))))
                if key in faces:
                    del faces[key]
                else:
                    faces[key] = (cell, axis, sign)
    patches = []
    edges = []
    u = np.linspace(-1, 1, 5)
    uv = np.array(list(itertools.product(u, u)))
    for cell, axis, sign in faces.values():
        others = [i for i in range(3) if i != axis]
        p = np.zeros((25, 3))
        p[:, axis] = sign
        p[:, others] = uv
        q = (basis(p, degree)[0] @ cell).reshape(5, 5, 3)
        for i in range(4):
            for j in range(4):
                patches.append(q[[i, i + 1, i + 1, i], [j, j, j + 1, j + 1]])
        edges.extend([q[0], q[-1], q[:, 0], q[:, -1]])
    ax.add_collection3d(
        Poly3DCollection(patches, facecolor=color, edgecolor="none", alpha=alpha)
    )
    ax.add_collection3d(
        Line3DCollection(edges, colors="#765b37", linewidths=0.32, alpha=alpha)
    )
    ax.auto_scale_xyz(*cells.reshape(-1, 3).T)


def mapping():
    fig = plt.figure(figsize=(7, 5.1), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.065, 1, 0.935))
    a = fig.add_subplot(221)
    b = fig.add_subplot(222)
    x = np.linspace(-1, 1, 201)

    def mapped(x, t):
        return (
            0.18 * np.sin(3 * x)
            + t * (1 - 0.18 * np.sin(3 * x))
            + 0.14 * np.sin(np.pi * t) * np.cos(2 * x)
        )

    for t in np.linspace(0, 1, 7):
        a.plot(x, mapped(x, t), color=C2, lw=0.8)
    for xx in np.linspace(-1, 1, 9):
        t = np.linspace(0, 1, 101)
        a.plot(np.full_like(t, xx), mapped(xx, t), color=C2, lw=0.8)
    a.plot(x, mapped(x, 0), color=C1, lw=2, label="terrain")
    a.plot(x, mapped(x, 0.5), color=C3, lw=2, label="geological interface")
    a.set(
        xlim=(-1.05, 1.05),
        ylim=(1.1, -0.3),
        xlabel="Physical horizontal position",
        ylabel="Physical depth",
        title="Physical mesh: schematic section",
    )
    a.set_xticks([])
    a.set_yticks([])
    # A figure-level legend keeps both boundary labels outside the mesh section.
    handles, boundary_labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        boundary_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    for t in np.linspace(0, 1, 7):
        b.plot([-1, 1], [t, t], color=C2, lw=0.8)
    for xx in np.linspace(-1, 1, 9):
        b.plot([xx, xx], [0, 1], color=C2, lw=0.8)
    b.plot([-1, 1], [0, 0], color=C1, lw=2)
    b.plot([-1, 1], [0.5, 0.5], color=C3, lw=2)
    b.set(
        xlim=(-1.05, 1.05),
        ylim=(1.1, -0.3),
        xlabel="Logical horizontal coordinate",
        ylabel="Logical depth",
        title="Logical block: interfaces aligned",
    )
    b.set_xticks([])
    b.set_yticks([])
    c = fig.add_subplot(223, projection="3d")
    d = fig.add_subplot(224, projection="3d")
    cells = np.load(ROOT / "results_accuracy/curved.npz")["tilted_ellipsoid_p2_cells"]
    cell = cells[np.argmax(mapped_centres(cells)[:, 0])]
    q = np.array(list(itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)))
    for ax, nodes, isphysical in ((c, cell, True), (d, Q2_POINTS, False)):
        for axis in range(3):
            for signs in itertools.product((-1, 1), repeat=2):
                p = np.zeros((31, 3))
                p[:, axis] = np.linspace(-1, 1, 31)
                p[:, [i for i in range(3) if i != axis]] = signs
                edge = basis(p, 2)[0] @ nodes
                ax.plot(*edge.T, color=C2, lw=1)
        ax.scatter(*nodes.T, s=9, color=C2, alpha=0.75)
        g = basis(q, 2)[0] @ nodes
        ax.scatter(*g.T, s=18, color=C1, marker="x")
        ax.set_box_aspect((1, 1, 0.75))
        ax.view_init(24, -55)
        ax.tick_params(labelsize=6, pad=0)
        ax.set_title(
            "Mapped Q2 cell (meters)" if isphysical else "Reference cube: 27 nodes",
            fontsize=9,
            pad=0,
        )
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        if isphysical:
            ax.invert_zaxis()
            ax.set(xlabel="x", ylabel="y", zlabel="")
            ax.text2D(0.03, 0.9, "z", transform=ax.transAxes, fontsize=8)
            ax.xaxis.labelpad = 0
            ax.yaxis.labelpad = 0
            ax.zaxis.labelpad = 0
        else:
            ax.set(xlabel=r"$\xi$", ylabel=r"$\eta$", zlabel=r"$\zeta$")
    fig.add_artist(
        FancyArrowPatch(
            (0.44, 0.31),
            (0.57, 0.31),
            arrowstyle="<-",
            mutation_scale=14,
            transform=fig.transFigure,
            color="#333",
            lw=1.2,
        )
    )
    fig.text(0.505, 0.335, r"$\mathbf{y}_c(\xi,\eta,\zeta)$", ha="center", fontsize=9)
    fig.text(
        0.5,
        0.014,
        "Blue: geometry nodes / edges     Red crosses: quadrature points (q = 2 shown)",
        ha="center",
        fontsize=7,
    )
    for ax in (a, b, c, d):
        ax.set_axis_off()
        if hasattr(ax, "zaxis"):
            for txt in list(ax.texts):
                txt.remove()
    save(fig, "fig01_mapping", [a, b, c, d])


def models():
    z = np.load(ROOT / "results_accuracy/curved.npz")
    p = np.load(ROOT / "results_accuracy/polyhedra.npz")
    fig = plt.figure(figsize=(7, 5.1), layout="constrained")
    axes = []
    entries = [
        ("Sphere Q1", "sphere_p1_cells"),
        ("Sphere Q2", "sphere_p2_cells"),
        ("Ellipsoid Q1", "tilted_ellipsoid_p1_cells"),
        ("Ellipsoid Q2", "tilted_ellipsoid_p2_cells"),
    ]
    for i, (title, key) in enumerate(entries):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        axes.append(ax)
        hex_surface(ax, z[key])
        spatial(ax, title + " (256 cells)")
    for i, (name, title) in enumerate(
        (("irregular_convex", "Convex (64 cells)"), ("concave", "Concave (80 cells)"))
    ):
        ax = fig.add_subplot(2, 3, i + 5, projection="3d")
        axes.append(ax)
        hex_surface(ax, p[name + "_cells"])
        spatial(ax, title)
        if i:
            ax.view_init(28, 65)
    save(fig, "fig02_benchmark_models", axes)


def profile(shape, name, magnetic=False, poly=False):
    z = np.load(ROOT / "results_publication/response_profiles.npz")
    x = z["observations"][:, 0]
    keys = (
        ("potential_A", "field_nT", "gradient_nT_m")
        if magnetic
        else ("potential_m2_s2", "gravity_mGal", "gradient_E")
    )
    titles = (
        (r"$\phi$ (A)", r"$B_z$ (nT)", r"$C_{zz}$ (nT/m)")
        if magnetic
        else (r"$U$ (m$^2$/s$^2$)", r"$g_z$ (mGal)", r"$T_{zz}$ (E)")
    )
    units = ("A", "nT", "nT/m") if magnetic else (r"m$^2$/s$^2$", "mGal", "E")
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.4), layout="constrained")
    for j, key in enumerate(keys):
        take = lambda a: a if a.ndim == 1 else (a[:, 2] if a.ndim == 2 else a[:, 2, 2])
        if poly:
            for body, color in (("convex", C2), ("concave", C1)):
                pre = body + ("_magnetic" if magnetic else "_gravity")
                ref = take(z[pre + "_reference_" + key])
                val = take(z[pre + "_q4_" + key])
                axes[0, j].plot(x, ref, color=color, lw=1.4, label=body + " reference")
                axes[0, j].plot(
                    x[::6],
                    val[::6],
                    "o",
                    ms=2.6,
                    mfc="none",
                    mec=color,
                    label=body + " q=4",
                )
                axes[1, j].plot(x, val - ref, color=color, label=body)
        else:
            ref = take(z[shape + "_reference_" + key])
            axes[0, j].plot(x, ref, "k-", lw=1.5, label="Reference")
            alternatives = (
                (("computed", "Q2, solved M", C2),)
                if magnetic
                else (("p1", "Q1", C1), ("p2", "Q2", C2))
            )
            for prefix, label, color in alternatives:
                val = take(z[shape + "_" + prefix + "_" + key])
                axes[0, j].plot(
                    x[::5],
                    val[::5],
                    ("o" if prefix != "p1" else "s"),
                    ms=3,
                    mfc="none",
                    mec=color,
                    label=label,
                )
                axes[1, j].plot(x, val - ref, color=color, label=label)
            if not magnetic:
                # The same vertical axis would hide Q2; explicitly labeled second axis.
                ax2 = axes[1, j].twinx()
                q2 = take(z[shape + "_p2_" + key]) - ref
                axes[1, j].lines[-1].remove()
                ax2.plot(x, q2, color=C2)
                ax2.tick_params(axis="y", labelsize=6, labelcolor=C2)
                ax2.set_ylabel("Q2 residual (" + units[j] + ")", color=C2, fontsize=7)
                ax2.ticklabel_format(
                    axis="y", style="sci", scilimits=(0, 0), useMathText=True
                )
                axes[1, j].set_ylabel("Q1 residual (" + units[j] + ")", color=C1)
        axes[0, j].set_ylabel(titles[j])
        axes[1, j].axhline(0, color=".7", lw=0.6)
        if magnetic or poly:
            axes[1, j].set_ylabel("Residual (" + units[j] + ")")
        for i in (0, 1):
            axes[i, j].set_xlabel("x (m), y = 0")
            axes[i, j].grid(alpha=0.18)
            axes[i, j].ticklabel_format(
                axis="y", style="sci", scilimits=(-2, 3), useMathText=True
            )
        if j == 0:
            axes[0, j].legend(fontsize=6, loc="best")
    save(fig, name, axes)


def map_panel(fig, ax, obs, v, title, unit, limit=None, sequential=False):
    n = int(round(np.sqrt(len(obs))))
    assert n * n == len(obs)
    if sequential:
        lo, hi = (float(v.min()), float(v.max())) if limit is None else limit
        cmap = "viridis"
    else:
        limit = max(np.max(abs(v)), 1e-30) if limit is None else limit
        lo, hi = -limit, limit
        cmap = "RdBu_r"
    # Contours connect directly computed nodes; no additional data are inferred.
    im = ax.contourf(
        obs[:, 0].reshape(n, n),
        obs[:, 1].reshape(n, n),
        v.reshape(n, n),
        levels=np.linspace(lo, hi, 33),
        cmap=cmap,
        vmin=lo,
        vmax=hi,
    )
    aligned_colorbar(fig, ax, im, unit)
    ax.set(
        xlabel="x (m)",
        ylabel="y (m)" if ax.get_subplotspec().is_first_col() else "",
        aspect="equal",
    )
    ax.tick_params(labelsize=6)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    return im


def dual_geometry():
    g = np.load(ROOT / "results_accuracy/terrain.npz")
    m = np.load(ROOT / "results_forward/magnetic_dual.npz")
    fig = plt.figure(figsize=(7, 4.9), layout="constrained")
    axes = []
    ax = fig.add_subplot(221, projection="3d")
    axes.append(ax)
    top = np.c_[g["xy"], g["horizons"][0]]
    ax.add_collection3d(
        Poly3DCollection(
            top[g["triangles"]],
            facecolor="#7dbec9",
            edgecolor="#257286",
            linewidth=0.3,
            alpha=0.35,
        )
    )
    hex_surface(ax, g["cells"][g["region"] == 2])
    ax.scatter(*g["observations"].T, s=3, color="k")
    spatial(
        ax,
        "Gravity: terrain, lens and receivers",
        ((-380, 380), (-380, 380), (390, -120)),
    )
    ax = fig.add_subplot(222, projection="3d")
    axes.append(ax)
    nodes = m["nodes"]
    top = nodes[0]
    faces = [
        top[[i, i + 1, i + 1, i], [j, j, j + 1, j + 1]]
        for i in range(8)
        for j in range(8)
    ]
    ax.add_collection3d(
        Poly3DCollection(
            faces, facecolor="#7dbec9", edgecolor="#257286", linewidth=0.3, alpha=0.3
        )
    )
    # Region numbering is 0=overburden, 1=host, 2=lens, 3=basement.
    hex_surface(ax, m["cells"][m["region"] == 2])
    ax.scatter(*m["observations_m"][::8].T, s=1.6, color="k")
    spatial(
        ax,
        "Magnetic: distinct fitted construction",
        ((-420, 420), (-420, 420), (450, -130)),
    )
    ax = fig.add_subplot(223)
    axes.append(ax)
    # Actual planar model section; evaluate region properties on a dense display grid.
    from .accuracy_geometry import TerrainModel

    model = TerrainModel()
    x = np.linspace(-360, 360, 401)
    z = np.linspace(-90, 365, 301)
    xx, zz = np.meshgrid(x, z)
    v = model.property_at(np.c_[xx.ravel(), np.zeros(xx.size), zz.ravel()]).reshape(
        xx.shape
    )
    im = ax.pcolormesh(x, z, v, cmap="viridis", vmin=-120, vmax=1600, shading="nearest")
    aligned_colorbar(fig, ax, im, "Density contrast (kg/m³)")
    ax.set(
        xlabel="x (m), y = 0",
        ylabel="z (m)",
        ylim=(365, -90),
        title="Gravity material section",
    )
    ax = fig.add_subplot(224)
    axes.append(ax)
    # A true logical mesh sheet; lateral warp means physical y is not identically zero.
    sheet = nodes[:, 4, :, :]
    colors = ["#86c5cc"] * 3 + ["#e8ac56"] * 2 + ["#ddd"] * 3
    for k in range(8):
        for i in range(8):
            points = sheet[[k, k, k + 1, k + 1], [i, i + 1, i + 1, i]][:, [0, 2]]
            ax.fill(
                points[:, 0],
                points[:, 1],
                facecolor=colors[k],
                edgecolor="#555",
                lw=0.45,
            )
    ax.set(
        xlabel="x (m), logical central sheet",
        ylabel="z (m)",
        ylim=(440, -110),
        title="Magnetic mesh: shared interfaces",
    )
    save(fig, "fig12_dual_geometry", axes)


def gravity_terrain(errors=False):
    z = np.load(ROOT / "results_publication/dense_terrain_maps.npz")
    obs = z["observations"]
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.9), layout="constrained")
    for j, (key, title, unit) in enumerate(
        (
            ("potential_m2_s2", "U", "m²/s²"),
            ("gravity_mGal", "gz", "mGal"),
            ("gradient_E", "Tzz", "E"),
        )
    ):
        take = lambda a: a if a.ndim == 1 else (a[:, 2] if a.ndim == 2 else a[:, 2, 2])
        ref = take(z["reference_" + key])
        got = take(z["bodyfit_q11_" + key])
        if errors:
            map_panel(
                fig, axes[0, j], obs, got - ref, "Fitted residual: " + title, unit
            )
            map_panel(
                fig,
                axes[1, j],
                obs,
                take(z["voxel_n36_f4_" + key]) - ref,
                "Prism residual: " + title,
                unit,
            )
        else:
            lim = (min(ref.min(), got.min()), max(ref.max(), got.max()))
            map_panel(
                fig,
                axes[0, j],
                obs,
                ref,
                "Reference: " + title,
                unit,
                lim,
                sequential=True,
            )
            map_panel(
                fig,
                axes[1, j],
                obs,
                got,
                "Fitted: " + title,
                unit,
                lim,
                sequential=True,
            )
    save(fig, "fig14_terrain_errors" if errors else "fig13_terrain_responses", axes)


CASES = [
    "weak_induced",
    "weak_with_remanence",
    "strong_no_demag",
    "strong_self_demag",
    "anisotropic_no_demag",
    "anisotropic_self_demag",
    "combined",
]
CASE_NAMES = [
    "Weak induction",
    "Weak + remanence",
    "Strong isotropic",
    "Strong isotropic\n+ demagnetization",
    "Anisotropic",
    "Anisotropic\n+ demagnetization",
    "Anisotropic + remanence\n+ demagnetization",
]


def scenarios():
    z = np.load(ROOT / "results_forward/magnetic_dual.npz")
    obs = z["observations_m"]
    fig, axes = plt.subplots(3, 3, figsize=(7, 6.0), layout="constrained")
    lim = max(np.max(abs(z[c + "_exact_nT"])) for c in CASES)
    for i, (case, title) in enumerate(zip(CASES, CASE_NAMES)):
        map_panel(fig, axes.flat[i], obs, z[case + "_exact_nT"], title, "nT", lim)
        axes.flat[i].text(
            0.03,
            0.94,
            f'peak {np.max(abs(z[case+"_exact_nT"])):.0f} nT',
            transform=axes.flat[i].transAxes,
            fontsize=6,
            va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        )
    map_panel(
        fig,
        axes.flat[7],
        obs,
        z["strong_self_demag_exact_nT"] - z["strong_no_demag_exact_nT"],
        "Strong demagnetization\nchange",
        "nT",
    )
    map_panel(
        fig,
        axes.flat[8],
        obs,
        z["combined_exact_nT"] - z["anisotropic_self_demag_exact_nT"],
        "Coupled remanence\nchange",
        "nT",
    )
    save(fig, "fig15_magnetic_scenarios", axes)


def mag_components(tensor=False):
    z = np.load(ROOT / "results_forward/magnetic_dual.npz")
    obs = z["observations_m"]
    if tensor:
        items = [
            (z["combined_gradient_nT_m"][:, i, j], f"C{a}{b}", "nT/m")
            for i, j, a, b in (
                (0, 0, "x", "x"),
                (0, 1, "x", "y"),
                (0, 2, "x", "z"),
                (1, 1, "y", "y"),
                (1, 2, "y", "z"),
                (2, 2, "z", "z"),
            )
        ]
        fig, axes = plt.subplots(2, 3, figsize=(7, 4.8), layout="constrained")
    else:
        items = [(z["combined_potential_A"], "Magnetic potential", "A")] + [
            (z["combined_field_nT"][:, i], "B" + a, "nT") for i, a in enumerate("xyz")
        ]
        fig, axes = plt.subplots(2, 2, figsize=(7, 5.1), layout="constrained")
    for ax, (v, title, unit) in zip(axes.flat, items):
        map_panel(fig, ax, obs, v, title, unit)
    save(
        fig, "fig17_magnetic_gradient" if tensor else "fig16_magnetic_components", axes
    )


def exact_total():
    z = np.load(ROOT / "results_forward/magnetic_dual.npz")
    obs = z["observations_m"]
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.2), layout="constrained")
    lim = max(abs(z["combined_exact_nT"]))
    map_panel(
        fig,
        axes[0, 0],
        obs,
        z["combined_exact_nT"],
        "Exact total-field anomaly",
        "nT",
        lim,
    )
    map_panel(
        fig,
        axes[0, 1],
        obs,
        z["combined_linear_nT"],
        "Projected total-field anomaly",
        "nT",
        lim,
    )
    map_panel(
        fig,
        axes[1, 0],
        obs,
        z["combined_projection_error_nT"],
        "Exact − projected",
        "nT",
    )
    theta = np.linspace(0, np.pi, 361)
    ax = axes[1, 1]
    for r, color in ((0.01, C2), (0.1, C3), (0.5, C1)):
        # Algebraic error of the projection, normalized by anomaly magnitude.
        e = (
            (np.sqrt(1 + 2 * r * np.cos(theta) + r * r) - 1 - r * np.cos(theta))
            / r
            * 100
        )
        ax.plot(theta * 180 / np.pi, e, color=color, label=f"|Ba|/|B0| = {r}")
    ax.set(
        xlabel="Angle between B0 and Ba (degrees)",
        ylabel="Projection error / |Ba| (%)",
        title="Directional dependence of approximation",
    )
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)
    save(fig, "fig18_exact_total_field", axes)


def magnetization():
    z = np.load(ROOT / "results_forward/magnetic_dual.npz")
    centres = mapped_centres(z["cells"])
    lens = z["region"] == 2
    e = np.load(ROOT / "results_publication/ellipsoid.npz")
    fig = plt.figure(figsize=(7, 5.2), layout="constrained")
    axes = []
    lim = max(
        np.linalg.norm(z[c + "_M_A_m"][lens], axis=1).max()
        for c in ("anisotropic_self_demag", "combined")
    )
    norm = Normalize(0, lim)
    for i, case in enumerate(("anisotropic_self_demag", "combined")):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        axes.append(ax)
        m = z[case + "_M_A_m"][lens]
        xyz = centres[lens]
        mag = np.linalg.norm(m, axis=1)
        col = plt.cm.viridis(norm(mag))
        ax.quiver(
            *xyz.T,
            *(m / mag[:, None]).T,
            length=32,
            normalize=False,
            colors=col,
            linewidth=0.7,
        )
        ax.auto_scale_xyz(*xyz.T)
        spatial(
            ax,
            "Lens M: " + ("anisotropy + demag." if i == 0 else "also with remanence"),
        )
        aligned_colorbar(
            fig, ax, ScalarMappable(norm=norm, cmap="viridis"), "|M| (A/m)"
        )
    ax = fig.add_subplot(223)
    axes.append(ax)
    change = np.linalg.norm(e["finest_M"] - e["reference_M"], axis=1)
    im = ax.scatter(
        e["finest_centres"][:, 0],
        e["finest_centres"][:, 2],
        c=change,
        s=5,
        cmap="magma",
    )
    aligned_colorbar(fig, ax, im, "|M − Mref| (A/m)")
    ax.set(xlabel="x (m)", ylabel="z (m)", title="Ellipsoid: magnetization error")
    ax.invert_yaxis()
    ax = fig.add_subplot(224)
    axes.append(ax)
    values = [
        np.max(abs(z[a + "_exact_nT"] - z[b + "_exact_nT"]))
        for a, b in [
            ("weak_with_remanence", "weak_induced"),
            ("strong_self_demag", "strong_no_demag"),
            ("anisotropic_no_demag", "strong_no_demag"),
            ("combined", "anisotropic_self_demag"),
        ]
    ]
    bars = ax.barh(
        ["Weak: add Mr", "Strong: add demag.", "Scalar → tensor", "Coupled: add Mr"],
        values,
        color=[C1, C2, C3, "#6a519f"],
    )
    for bar, v in zip(bars, values):
        ax.text(
            v + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.0f}",
            va="center",
            fontsize=7,
        )
    ax.set(
        xlabel="Peak paired change in exact ΔT (nT)",
        xlim=(0, max(values) * 1.2),
        title="Physical changes, not numerical errors",
    )
    ax.margins(y=0.12)
    ax.invert_yaxis()
    save(fig, "fig19_magnetization", axes)


def gravity_all(errors=False):
    z = np.load(ROOT / "results_publication/dense_terrain_maps.npz")
    obs = z["observations"]
    fields = {
        k: z["bodyfit_q11_" + k] - (z["reference_" + k] if errors else 0)
        for k in ("gravity_mGal", "gradient_E")
    }
    items = [
        (fields["gravity_mGal"][:, i], "g" + a, "mGal") for i, a in enumerate("xyz")
    ]
    items += [
        (fields["gradient_E"][:, i, j], f"T{a}{b}", "E")
        for i, j, a, b in (
            (0, 0, "x", "x"),
            (0, 1, "x", "y"),
            (0, 2, "x", "z"),
            (1, 1, "y", "y"),
            (1, 2, "y", "z"),
            (2, 2, "z", "z"),
        )
    ]
    fig, axes = plt.subplots(3, 3, figsize=(7, 6.5), layout="constrained")
    for ax, (v, title, unit) in zip(axes.flat, items):
        map_panel(
            fig,
            ax,
            obs,
            v,
            ("Residual " if errors else "") + title,
            unit,
            sequential=not errors and v.min() * v.max() > 0,
        )
    save(
        fig,
        "figA2_gravity_component_errors" if errors else "figA1_gravity_components",
        axes,
    )


def main():
    """Run the documented module workflow and write its designated output files."""
    OUT.mkdir(exist_ok=True, parents=True)
    RECORD.clear()
    STYLE_AUDIT.clear()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    mapping()
    models()
    profile("sphere", "fig03_sphere_responses")
    profile("tilted_ellipsoid", "fig04_ellipsoid_gravity_responses")
    # Reuse unchanged archived convergence/cost curves, with the new numbering.
    names = {
        "fig02_gravity_curved": "fig05_gravity_convergence",
        "fig03_integration_controls": "fig07_integration_controls",
        "fig04_magnetic_ellipsoid": "fig09_magnetic_convergence",
        "fig05_magnetic_polyhedra": "fig11_magnetic_poly_convergence",
        "fig08_cost": "fig20_cost",
    }
    original = base.finish
    base.finish = lambda fig, name, axes: save(fig, names[name], axes)
    base.gravity_curved()
    profile("", "fig06_polyhedron_gravity_responses", poly=True)
    base.integration()
    profile("mag_ellipsoid", "fig08_ellipsoid_magnetic_responses", magnetic=True)
    base.mag_ellipsoid()
    profile("", "fig10_polyhedron_magnetic_responses", magnetic=True, poly=True)
    base.poly_mag()
    dual_geometry()
    gravity_terrain()
    gravity_terrain(True)
    scenarios()
    mag_components()
    mag_components(True)
    exact_total()
    magnetization()
    base.performance()
    base.finish = original
    gravity_all()
    gravity_all(True)
    (OUT / "figure_manifest.json").write_text(
        json.dumps(dict(main_figures=20, appendix_figures=2, files=RECORD), indent=2)
        + "\n"
    )
    (OUT / "figure_style_audit.json").write_text(
        json.dumps(STYLE_AUDIT, indent=2) + "\n"
    )
    print("Generated 20 main and 2 appendix figures:", OUT)


if __name__ == "__main__":
    main()
