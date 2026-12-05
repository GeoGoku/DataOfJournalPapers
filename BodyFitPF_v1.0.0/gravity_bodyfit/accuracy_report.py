"""Audit, plot, and package the independent accuracy / parameter campaign.

Read archived accuracy experiments and prepare their diagnostic report. The numerical kernels are defined in separate modules.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import base64, hashlib, html, json, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .accuracy_experiments import OUT, ROOT, KEYS
from .forward_mesh import FACES


def load(name):
    """Read a previously saved numerical result; no forward calculation is performed."""
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save(name, value):
    """Write the result record in the module output directory."""
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def pct(x):
    return f"{100*x:.5g}%"


def e(row, key="gradient_E"):
    return row["errors"][key]["relative_l2"]


def audit(run_tests=True):
    """Check physical regressions and archived evidence; write explicit pass/fail diagnostics."""
    checks = {}
    for stage in ("polyhedra", "curved", "terrain", "near_field"):
        checks[stage + "_complete"] = load("status_" + stage + ".json")["complete"]
    if run_tests:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "gravity_bodyfit.test_forward",
                "gravity_bodyfit.test_accuracy",
                "-v",
            ],
            cwd=ROOT.parent,
            capture_output=True,
            text=True,
        )
        (OUT / "physics_tests.log").write_text(
            proc.stdout + proc.stderr, encoding="utf-8"
        )
        checks["14_physics_tests"] = proc.returncode == 0
    else:
        log = (OUT / "physics_tests.log").read_text(encoding="utf-8")
        checks["14_physics_tests"] = "Ran 14 tests" in log and log.rstrip().endswith(
            "OK"
        )
    p = load("polyhedra.json")
    c = load("curved.json")
    t = load("terrain.json")
    n = load("near_field.json")
    checks["ESA_crosscheck"] = all(
        max(a["relative_l2"] for a in r["comparison"].values()) < 2e-9
        for r in p["external_comparison"] + t["external_comparison"]
    )
    checks["ESA_near_face_crosscheck"] = (
        max(a["relative_l2"] for a in n["external_comparison"].values()) < 1e-8
    )
    checks["polyhedron_geometry_preserved"] = all(
        r["geometry_volume_relative_error"] < 1e-10 for r in p["integration"]
    )
    checks["polyhedron_q8_accuracy"] = all(
        max(a["relative_l2"] for a in r["errors"].values()) < 1e-10
        for r in p["integration"]
        if r["order"] == 8
    )
    checks["curved_quadrature_separated"] = all(
        max(a["relative_l2"] for a in r["q6_q10_selected"].values()) < 1e-8
        for r in c["refinement"]
    )
    checks["q2_improves_same_layout"] = all(
        e(
            next(
                x
                for x in c["refinement"]
                if x["shape"] == r["shape"] and x["n"] == r["n"] and x["degree"] == 2
            )
        )
        < e(r) / 20
        for r in c["refinement"]
        if r["degree"] == 1
    )
    checks["q2_curved_finest_below_1e4_relative"] = all(
        e(r) < 1e-4 for r in c["refinement"] if r["n"] == 8 and r["degree"] == 2
    )
    checks["terrain_q11_below_1e4_relative"] = any(
        r["order"] == 11 and max(a["relative_l2"] for a in r["errors"].values()) < 1e-4
        for r in t["bodyfit"]
    )
    checks["near_field_absolute_tolerances"] = all(
        n["adaptive"]["errors"][k]["max_absolute"] < tol
        for k, tol in zip(KEYS, (2e-9, 2e-5, 2e-3))
    )
    checks["curved_control_reference_converged"] = (
        max(a["relative_l2"] for a in c["control_reference_q16_q22"].values()) < 1e-7
    )
    volumes = [r["quality"]["volume_m3"] for r in c["controls"] if not r["rejected"]]
    checks["internal_curved_controls_preserve_volume"] = (
        max(volumes) - min(volumes)
    ) / np.mean(volumes) < 1e-11
    for file in OUT.glob("*.npz"):
        with np.load(file) as data:
            checks[file.stem + "_arrays_finite"] = all(
                np.all(np.isfinite(data[k])) for k in data.files
            )
    checks = {k: bool(v) for k, v in checks.items()}
    result = dict(
        all_passed=all(checks.values()),
        checks=checks,
        scope="Exterior uniform/piecewise-constant gravity; sampled mesh validity; no universal geometry guarantee",
    )
    save("audit.json", result)
    if not result["all_passed"]:
        raise RuntimeError(
            "Audit failed: " + str([k for k, v in checks.items() if not v])
        )
    return p, c, t, n


def figures(p, c, t, n):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 170,
        }
    )
    poly = np.load(OUT / "polyhedra.npz")
    terrain = np.load(OUT / "terrain.npz")
    fig = plt.figure(figsize=(15, 4.7), layout="constrained")
    for k, name in enumerate(("irregular_convex", "concave")):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        v = poly[name + "_vertices"]
        faces = poly[name + "_faces"]
        # Show the actual quad faces of the hexahedral volume mesh.
        cells = poly[name + "_cells"]
        boundary = {}
        for cell in cells:
            for face in cell[FACES]:
                key = tuple(sorted(map(tuple, np.round(face, 7))))
                if key in boundary:
                    del boundary[key]
                else:
                    boundary[key] = face
        ax.add_collection3d(
            Poly3DCollection(
                list(boundary.values()),
                facecolor="#eaa159",
                edgecolor="#643e20",
                linewidth=0.65,
                alpha=0.95,
            )
        )
        ax.auto_scale_xyz(v[:, 0], v[:, 1], v[:, 2])
        ax.invert_zaxis()
        ax.set_box_aspect((1, 1, 1))
        ax.set(
            title="Concave body" if k else "Irregular convex body",
            xlabel="x (m)",
            ylabel="y (m)",
            zlabel="z down (m)",
        )
        ax.view_init(30 if k else 23, 65 if k else -60)
    ax = fig.add_subplot(133, projection="3d")
    xy = terrain["xy"]
    tri = terrain["triangles"]
    hh = terrain["horizons"]
    surface = np.c_[xy, hh[0]]
    ax.add_collection3d(
        Poly3DCollection(
            surface[tri],
            facecolor="#58a9b3",
            edgecolor="#2b6870",
            linewidth=0.45,
            alpha=0.45,
        )
    )
    faces = {}
    for cell in terrain["cells"][terrain["region"] == 2]:
        for face in cell[FACES]:
            key = tuple(sorted(map(tuple, np.round(face, 7))))
            if key in faces:
                del faces[key]
            else:
                faces[key] = face
    ax.add_collection3d(
        Poly3DCollection(
            list(faces.values()),
            facecolor="#e78b3e",
            edgecolor="#8a4e25",
            linewidth=0.35,
            alpha=0.95,
        )
    )
    ax.scatter(*terrain["observations"].T, s=4, color="#29394d")
    ax.set(
        xlim=(-370, 370),
        ylim=(-370, 370),
        zlim=(380, -110),
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z down (m)",
        title="Terrain + folded buried lens",
    )
    ax.set_box_aspect((1, 1, 0.7))
    ax.view_init(21, -58)
    fig.savefig(OUT / "geometry.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for row, name in enumerate(("sphere", "tilted_ellipsoid")):
        for col, key in enumerate(KEYS):
            ax = axes[row, col]
            for degree, color in ((1, "#bb6335"), (2, "#087f8c")):
                rr = [
                    r
                    for r in c["refinement"]
                    if r["shape"] == name and r["degree"] == degree
                ]
                ax.loglog(
                    [r["cells"] for r in rr],
                    [100 * e(r, key) for r in rr],
                    "o-",
                    color=color,
                    label=f"Q{degree} geometry",
                )
            ax.set(
                xlabel="Number of hexahedra",
                ylabel="Relative L2 error (%)",
                title=f'{name.replace("_"," ")} / '
                + ("potential", "gravity", "gradient")[col],
            )
            ax.grid(alpha=0.2)
            ax.legend()
            ax.set_xticks([256, 864, 2048], ["256", "864", "2048"])
            ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(OUT / "curved_convergence.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for name in ("irregular_convex", "concave"):
        for level in (0, 1):
            rr = [
                r
                for r in p["integration"]
                if r["shape"] == name and r["refinement"] == level
            ]
            axes[0].semilogy(
                [r["order"] for r in rr],
                [100 * e(r) for r in rr],
                "o-",
                label=f'{name}, {rr[0]["cells"]} cells',
            )
    axes[0].set(
        xlabel="Gauss points per axis",
        ylabel="Gradient relative L2 error (%)",
        title="Same exact polyhedral geometry",
    )
    axes[0].legend(fontsize=8)
    for r in n["fixed_order"]:
        axes[1].loglog(
            n["distances_m"],
            r["max_tensor_error_by_distance_E"],
            "o-",
            label=f'q={r["order"]}',
        )
    axes[1].scatter(
        [2],
        [n["adaptive"]["errors"]["gradient_E"]["max_absolute"]],
        marker="*",
        s=90,
        c="black",
        label="adaptive (4 near-face points)",
    )
    axes[1].axhline(0.002, color="gray", ls=":", label="adaptive requested tolerance")
    axes[1].set(
        xlabel="Distance from selected face (m)",
        ylabel="Maximum tensor-component error (E)",
        title="Near-face stress test, 4 faces",
    )
    axes[1].set_xticks([2, 10, 30, 80], ["2", "10", "30", "80"])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(OUT / "polyhedron_nearfield.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.7), layout="constrained")
    valid = [r for r in p["distortion"] if not r["rejected"]]
    amplitudes = sorted(set(r["amplitude"] for r in valid))
    for order in (2, 4, 6, 8):
        rr = sorted(
            (r for r in valid if r["order"] == order), key=lambda r: r["amplitude"]
        )
        axes[0].semilogy(
            [r["amplitude"] for r in rr],
            [100 * e(r) for r in rr],
            "o-",
            label=f"q={order}",
        )
    axes[0].set(
        xlabel="Interior displacement / median edge length",
        ylabel="Gradient relative error (%)",
        title="Fixed outer boundary; interior nodes move",
    )
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    controls = [r for r in c["controls"] if not r["rejected"]]
    pairs = sorted(set((r["inner_ratio"], r["radial_power"]) for r in controls))
    matrix = np.array(
        [
            [
                next(
                    r["integration_difference"]["gradient_E"]["relative_l2"]
                    for r in controls
                    if r["inner_ratio"] == a
                    and r["radial_power"] == b
                    and r["order"] == q
                )
                for a, b in pairs
            ]
            for q in (3, 5, 7)
        ]
    )
    im = axes[1].imshow(np.log10(matrix), aspect="auto", cmap="viridis_r")
    axes[1].set_xticks(range(len(pairs)), [f"{a}\n{b}" for a, b in pairs])
    axes[1].set_yticks(range(3), ["q=3", "q=5", "q=7"])
    axes[1].set(
        xlabel="Inner cube ratio (top) / radial power (bottom)",
        title="Same Q2 sphere boundary; 20 m clearance",
    )
    fig.colorbar(im, ax=axes[1], label="log10(relative gradient integration error)")
    fig.savefig(OUT / "parameter_controls.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), layout="constrained")
    for layers, growth in sorted(
        set((r["layers_per_geologic_block"], r["growth"]) for r in t["bodyfit"])
    ):
        rr = [
            r
            for r in t["bodyfit"]
            if r["layers_per_geologic_block"] == layers and r["growth"] == growth
        ]
        axes[0].semilogy(
            [r["order"] for r in rr],
            [100 * e(r) for r in rr],
            "o-",
            label=f"layers={layers}, growth={growth:g}",
        )
    axes[0].set(
        xlabel="Gauss points per axis",
        ylabel="Gradient relative L2 error (%)",
        title="Fixed terrain + buried body",
    )
    axes[0].legend(fontsize=8)
    for samples, label in (
        (1, "Voxel centre assignment"),
        (4, "Voxel 4x4x4 volume fraction"),
    ):
        rr = [r for r in t["voxel"] if r["fraction_samples_per_axis"] == samples]
        axes[1].loglog(
            [r["active_cells"] for r in rr], [100 * e(r) for r in rr], "s-", label=label
        )
        axes[2].loglog(
            [r["seconds"] + r["setup_seconds"] for r in rr],
            [100 * e(r) for r in rr],
            "s-",
            label=label,
        )
    rr = [r for r in t["bodyfit"] if r["layers_per_geologic_block"] == 1]
    axes[1].scatter(
        [r["cells"] for r in rr],
        [100 * e(r) for r in rr],
        c="#087f8c",
        marker="o",
        label="Body-fit, vary quadrature",
    )
    axes[2].loglog(
        [r["seconds"] for r in rr],
        [100 * e(r) for r in rr],
        "o-",
        color="#087f8c",
        label="Body-fit, vary quadrature",
    )
    axes[1].set(
        xlabel="Active cells",
        ylabel="Gradient relative error (%)",
        title="Exact prism voxel comparator",
    )
    axes[1].legend(fontsize=7)
    axes[2].set(
        xlabel="Measured evaluation + quadrature / voxel setup (s)",
        ylabel="Gradient relative error (%)",
        title="This Python implementation / 49 receivers",
    )
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(OUT / "terrain_comparison.png")
    plt.close(fig)

    maps = np.load(OUT / "comparison_maps.npz")
    o = maps["observations"]
    count = int(np.sqrt(len(o)))
    ref = maps["reference_gradient_E"][:, 2, 2]
    arrays = [
        ref,
        maps["bodyfit_q11_gradient_E"][:, 2, 2] - ref,
        maps["voxel_n36_f4_gradient_E"][:, 2, 2] - ref,
    ]
    titles = ["Reference Tzz", "Body-fit q=11 error", "Voxel 36^3, fraction 4^3 error"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, a, title in zip(axes, arrays, titles):
        limit = max(abs(a))
        im = ax.pcolormesh(
            o[:, 0].reshape(count, count),
            o[:, 1].reshape(count, count),
            a.reshape(count, count),
            shading="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.set(
            title=title + f"\nmax |value| = {limit:.3g} E",
            xlabel="x (m)",
            ylabel="y (m)",
            aspect="equal",
        )
        fig.colorbar(im, ax=ax, label="E")
    fig.savefig(OUT / "terrain_error_maps.png")
    plt.close(fig)


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + html.escape(str(v)) + "</th>" for v in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def figure(name, caption):
    data = base64.b64encode((OUT / name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def report(p, c, t, n):
    best = min(t["bodyfit"], key=e)
    voxel = min(t["voxel"], key=e)
    finest = [r for r in c["refinement"] if r["n"] == 8 and r["degree"] == 2]
    compare = p["external_comparison"] + t["external_comparison"]
    cross = max(v["relative_l2"] for r in compare for v in r["comparison"].values())
    rows = [
        [
            r["shape"],
            r["n"],
            r["cells"],
            f'Q{r["degree"]}',
            pct(r["volume_relative_error"]),
        ]
        + [pct(e(r, k)) for k in KEYS]
        for r in c["refinement"]
    ]
    paramrows = []
    for inner, power in sorted(
        set((r["inner_ratio"], r["radial_power"]) for r in c["controls"])
    ):
        rr = [
            r
            for r in c["controls"]
            if r["inner_ratio"] == inner and r["radial_power"] == power
        ]
        if any(r["rejected"] for r in rr):
            paramrows.append([inner, power, "Rejected", "—", "—", "—"])
            continue
        paramrows.append(
            [inner, power, f'{rr[0]["quality"]["max_sampled_jacobian_condition"]:.2f}']
            + [
                pct(
                    next(r for r in rr if r["order"] == q)["integration_difference"][
                        "gradient_E"
                    ]["relative_l2"]
                )
                for q in (3, 5, 7)
            ]
        )
    terrainrows = [
        [r["layers_per_geologic_block"], r["growth"], r["cells"], r["order"]]
        + [pct(e(r, k)) for k in KEYS]
        + [f'{r["errors"]["gradient_E"]["max_absolute"]:.4g}', f'{r["seconds"]:.3f}']
        for r in t["bodyfit"]
    ]
    voxelrows = [
        [r["n"], r["fraction_samples_per_axis"], r["active_cells"]]
        + [pct(e(r, k)) for k in KEYS]
        + [f'{r["seconds"]+r["setup_seconds"]:.3f}']
        for r in t["voxel"]
    ]
    externalrows = [
        [
            r.get("shape", "terrain region " + str(r.get("region"))),
            f'{max(v["relative_l2"] for v in r["comparison"].values()):.3e}',
            r["esa_integrity_verify_passed"],
            f'{r["evaluation_seconds"]:.6f}',
        ]
        for r in compare
    ]
    bad = sorted(set(r["amplitude"] for r in p["distortion"] if r["rejected"]))
    text = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BodyFitPF gravity accuracy diagnostics</title>
<style>body{{max-width:1200px;margin:auto;padding:32px;font:16px/1.6 Arial,sans-serif;color:#203544}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;text-align:left}}table{{border-top:2px solid;border-bottom:2px solid}}th{{border-bottom:2px solid}}.scroll{{overflow:auto}}h2{{margin-top:40px}}figcaption{{font-size:14px}}a{{color:#0072b2}}</style>
<h1>Gravity accuracy: geometry, integration and mesh parameters</h1>
<p>English presentation revision: 5 December 2026. This diagnostic report uses
archived gravity experiments. The publication figures are generated separately
by <code>python -m gravity_bodyfit.reproduce_publication --mode figures</code>.</p>
<p>The largest gradient error for the 2048-cell Q2 sphere and tilted ellipsoid
is {max(e(r) for r in finest)*100:.4f}%. The best fitted terrain result has
{pct(e(best))} gradient error at 49 receivers. The largest relative difference
from the independent ESA implementation is {cross:.1e}.</p>
{figure('geometry.png','Asymmetric convex and concave bodies, followed by terrain and a buried thin body. Triangles define the independent polyhedral reference; production volume integration uses fitted hexahedra. Black points are terrain-following receivers.')}
<h2>Independent references and near-field controls</h2>
<p>Closed, non-self-intersecting planar polyhedra use independently implemented
Werner-Scheeres edge-logarithm and face-solid-angle expressions. Componentwise
comparisons use the ESA/TUM implementation of the Tsoulis formulas in
polyhedral-gravity 3.4.1. Neither reference uses the production volume kernel.
Fixed polyhedral boundaries isolate integration error. The sphere has an
exterior analytical solution; the ellipsoid uses a high-accuracy one-dimensional
integral, checked in the spherical limit and by spatial differentiation.</p>
<p>The sphere radius is 100 m. Ellipsoid semiaxes are 125, 80 and 48 m with
active extrinsic xyz rotations of 23, 31 and 17 degrees. Both centers are
(10, -15, 180) m and density contrast is 2000 kg/m3. The 7 by 7 receivers
are 30 m above the piecewise surface. In isolated-body tests, terrain sets
receiver positions without contributing source mass.</p>
{table(['Body','Largest reference/ESA relative difference','ESA VERIFY passed','ESA evaluation (s)'],externalrows)}
<p>ESA VERIFY rejects some concave or regional surfaces. These inputs retain
independently checked outward connectivity and positive-volume decompositions;
HEAL is not used. The original rejection is recorded before evaluating the
unchanged geometry with that check disabled. These elapsed times do not support
a claim that the Python implementation is faster than the compiled reference.</p>
{figure('polyhedron_nearfield.png','Left: fixed exact geometry with changing quadrature and internal refinement. Right: receivers at normal distances of 2, 10, 30 and 80 m from four selected faces. Adaptive results use only the four 2 m receivers.')}
<p>The adaptive maximum gradient-component error is
{n['adaptive']['errors']['gradient_E']['max_absolute']:.3e} E, compared with a
requested tolerance of 0.002 E. The conservative 3/5/7 difference estimator takes
{n['adaptive']['seconds']:.1f} s and substantially over-integrates these receivers.
Far-field quadrature settings therefore require separate near-field checks.</p>
<h2>Smooth-boundary geometry</h2>
<p>A central cube and six radial blocks sample the same continuous map. Q1 has
eight nodes per cell and Q2 has 27. Comparisons retain cell count, quadrature
and receiver positions; geometry storage and basis costs differ. Increasing
quadrature does not improve the represented boundary.</p>
{figure('curved_convergence.png','Potential, acceleration and gradient convergence. Main calculations use six Gaussian points per coordinate; selected receivers use ten points to check the remaining integration error.')}
{table(['Model','Subdivisions n','Cells','Geometry','Volume error','Potential error','Gravity error','Gradient error'],rows)}
<h2>Mesh-parameter controls</h2>
{figure('parameter_controls.png','Left: shared interior-node perturbations with the exact exterior boundary fixed. Right: inner-cube ratio and radial spacing for a fixed Q2 discrete surface, compared with high-order integration of that same surface.')}
{table(['Inner-cube half-width / radius','Radial power','Maximum sampled condition number','q=3 gradient error','q=5','q=7'],paramrows)}
<p>For this radial construction, inner_ratio=0.45 and radial_power=1 are useful
starting values, not universal constants. Begin with q=5 and compare q=7 or
local refinement. Layer growth must be selected with receiver distance in mind.
The rejected random displacement amplitudes are {bad}, relative to median edge
length; they are not general mesh-quality thresholds. Sampled Jacobians do not
prove global injectivity.</p>
<h2>Terrain and a buried thin body</h2>
<p>The horizontal domain spans -360 to 360 m and the base is 360 m deep.
Shallow, host, thin-body and basal density contrasts are 350, -120, 1600 and
220 kg/m3. The terrain and two interfaces share 5 by 5 horizontal nodes.
Every parameter test preserves these physical boundaries. The reference sums
independent polyhedral regions. Analytic rectangular-prism voxel calculations
use center assignment or 4 by 4 by 4 sampled volume fractions; these are
approximate fractions, not exact cut cells.</p>
{figure('terrain_comparison.png','Fixed physical boundaries with changing vertical layers, growth and quadrature. Error is plotted against cell count and elapsed time. Voxel time includes fraction assignment; fitted time includes quadrature setup and evaluation, excluding mesh generation and quality checks.')}
{figure('terrain_error_maps.png','Tzz and signed method-minus-reference residuals on the same receiver surface. Each panel uses its own scale in E. Reported aggregate errors use the complete gradient tensor.')}
{table(['Layers per block','Growth','Cells','Gauss points/axis','Potential error','Gravity error','Gradient error','Maximum gradient error (E)','Evaluation (s)'],terrainrows)}
{table(['Voxels/axis','Fraction samples/axis','Active cells','Potential error','Gravity error','Gradient error','Evaluation + assignment (s)'],voxelrows)}
<p>The best sampled voxel gradient error is {pct(e(voxel))}; the best fitted
error is {pct(e(best))}. Boundary preservation explains this example's advantage;
it does not establish a universal speed ratio.</p>
<h2>Reproduction and limits</h2>
<p>The forward method integrates physical kernels with mapped Jacobian weights.
No field PDE is solved. Tested smooth, convex, concave and terrain examples do
not constitute an automatic mesher for arbitrary topology. Triangulating a
nonplanar quadrilateral changes its geometry. Source properties are cellwise
constant and observations are exterior. See USER_MANUAL.txt for current API
checks and the separate publication audit for the 20-test release suite.</p>
<p>These historical timings were not fully isolated from system load. Use
results_publication/benchmarks.json for the paper's serial cost comparison.
Raw arrays, component errors, rejected controls, environments and test logs
remain in the result directories. Requirements and reproduction commands are
in RELEASE_README.txt. Reference theories are attributed to
<a href="https://doi.org/10.1007/BF00053511">Werner and Scheeres</a>,
<a href="https://esa.github.io/polyhedral-gravity-model/background/approach.html">Tsoulis and the ESA/TUM implementation</a>, and the
<a href="https://www.aanda.org/articles/aa/pdf/2018/07/aa33035-18.pdf">ellipsoidal Dirichlet integral (Appendix A)</a>.</p>
</html>"""
    (ROOT / "accuracy_report.html").write_text(text, encoding="utf-8")


def package():
    """Use the common publication packager, including all current dependencies."""
    from .publication_release import build

    build()


def main():
    """Run the documented module workflow and write its designated output files."""
    data = audit()
    figures(*data)
    report(*data)
    package()
    print("All audits, figures, report and bundle completed", flush=True)


if __name__ == "__main__":
    main()
