"""Acceptance checks for the publication closure, with explicit tested scope.

Regression and archived-result acceptance checks. This driver does not establish accuracy outside the documented benchmark scope.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import json, subprocess, sys, hashlib
from pathlib import Path
import numpy as np
from .publication_experiments import OUT, ROOT, save, errors
from .forward import gravity, magnetics


def load(name):
    """Read a previously saved numerical result; no forward calculation is performed."""
    return json.loads((OUT / name).read_text())


def audit(run_tests=True):
    """Check physical regressions and archived evidence; write explicit pass/fail diagnostics."""
    checks = {}
    for stage in ("polyhedra", "ellipsoid", "near_field"):
        checks[stage + "_complete"] = load("status_" + stage + ".json")["complete"]
    e = load("ellipsoid.json")
    p = load("polyhedra.json")
    b = load("benchmarks.json")
    near = load("near_field.json")
    checks["noncommuting_material_and_shape_axes"] = e["chi_N_commutator_norm"] > 0.01
    fine = next(r for r in e["rows"] if r["n"] == 6 and r["degree"] == 2)
    checks["q2_combined_ellipsoid_all_fields_below_0p05_percent"] = (
        max(x["relative_l2"] for x in fine["errors"].values()) < 5e-4
    )
    checks["finest_external_quadrature_checked"] = (
        max(x["relative_l2"] for x in fine["quadrature_7_11"].values()) < 1e-8
    )
    checks["independent_surface_orders_agree"] = fine["surface_8_12_M_relative"] < 1e-6
    for degree in (1, 2):
        rows = sorted(
            [r for r in e["rows"] if r["degree"] == degree], key=lambda r: r["n"]
        )
        checks[f"q{degree}_mesh_convergence"] = all(
            all(
                rows[i + 1]["errors"][k]["relative_l2"]
                < rows[i]["errors"][k]["relative_l2"]
                for i in range(len(rows) - 1)
            )
            for k in fine["errors"]
        )
    checks["q2_improves_q1_at_same_cell_count"] = all(
        next(x for x in e["rows"] if x["n"] == r["n"] and x["degree"] == 2)["errors"][
            "gradient_nT_m"
        ]["relative_l2"]
        < r["errors"]["gradient_nT_m"]["relative_l2"] / 10
        for r in e["rows"]
        if r["degree"] == 1
    )
    checks["polyhedron_all_observables_analytic"] = all(
        max(x["relative_l2"] for x in r["errors"].values()) < 1e-9
        for r in p["rows"]
        if r["order"] == 8
    )
    checks["independent_ESA_magnetic_reference"] = all(
        max(x["relative_l2"] for x in r["errors"].values()) < 5e-8
        and r["fd_step_change"] < 5e-8
        for r in p["external"]
    )
    checks["near_face_tolerance_unchanged"] = all(
        near["errors"][k]["max_absolute"] < tol
        for k, tol in zip(
            ("potential_m2_s2", "gravity_mGal", "gradient_E"), (2e-9, 2e-5, 2e-3)
        )
    )
    checks["serial_benchmark_complete"] = b["complete"] and len(b["rows"]) == 27
    checks["timing_repeats_and_peak_memory"] = all(
        len(r["evaluation_seconds"]) == 3
        and min(r["evaluation_seconds"]) > 0
        and r["peak_rss_mb"] > 0
        for r in b["rows"]
    )
    checks["two_shared_error_budgets"] = all(
        x["bodyfit"] is not None and x["voxel"] is not None
        for x in b["error_budgets"][:2]
    )
    for file in OUT.glob("*.npz"):
        with np.load(file) as a:
            checks[file.stem + "_finite"] = all(
                np.isfinite(a[k]).all() for k in a.files
            )
    profiles = json.loads((OUT / "response_profiles.json").read_text())
    checks["expanded_response_profile_checks"] = profiles["all_passed"] and all(
        profiles["checks"].values()
    )
    dense = load("dense_terrain_maps.json")
    maps = np.load(OUT / "dense_terrain_maps.npz")
    checks["dense_maps_1681_direct_receivers"] = dense["receivers"] == 1681 and maps[
        "observations"
    ].shape == (1681, 3)
    checks["dense_maps_gradient_below_0p01_percent"] = (
        dense["errors"]["bodyfit_q11"]["gradient_E"]["relative_l2"] < 1e-4
    )
    checks["dense_maps_independent_quadrature_check"] = (
        max(v["relative_l2"] for v in dense["quadrature_check"]["errors"].values())
        < 2e-5
    )
    if run_tests:
        cp = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "gravity_bodyfit.test_forward",
                "gravity_bodyfit.test_accuracy",
                "gravity_bodyfit.test_publication",
                "-v",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT.parent,
        )
        (OUT / "physics_tests.log").write_text(cp.stdout + cp.stderr, encoding="utf-8")
        checks["20_regression_tests"] = (
            cp.returncode == 0 and "Ran 20 tests" in cp.stderr
        )
    else:
        checks["20_regression_tests"] = (
            (OUT / "physics_tests.log").read_text().rstrip().endswith("OK")
        )
    # Archived dual-complex Q1 fields remain consistent with the unified API.
    old = np.load(ROOT / "results_forward/magnetic_dual.npz")
    sel = np.array([0, 115, 264, 402, 528])
    m = old["combined_M_A_m"]
    cells = old["cells"]
    got = magnetics(old["observations_m"][sel], cells, m, 11, check=False)
    comparison = errors(got, {k: old["combined_" + k][sel] for k in got})
    checks["archived_dual_magnetics_regression"] = (
        max(x["relative_l2"] for x in comparison.values()) < 2e-12
    )
    checks = {k: bool(v) for k, v in checks.items()}
    result = dict(
        all_passed=all(checks.values()),
        checks=checks,
        archived_dual_comparison=comparison,
        acceptance_scope="Exterior, cellwise constant properties, conforming Q1/Q2 geometry; noncommuting linear anisotropy/remanence/demagnetization verified on rotated ellipsoid; fixed polyhedral magnetic geometry checked independently; dense internal demagnetization and near-field cost retained as explicit limitations.",
    )
    save("audit.json", result)
    if not result["all_passed"]:
        raise RuntimeError(str([k for k, v in checks.items() if not v]))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    audit()
