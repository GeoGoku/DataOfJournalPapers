"""Serial subprocess benchmarks with three timed evaluations per configuration.

Each worker has a fresh process. Peak RSS includes Python, imports, reference
arrays, setup and one warm-up plus three calls; it is not just operator memory.
Setup and validation are reported separately from repeated field evaluation.

Serial timing protocol: a fresh worker, one numerical-library thread, one warm-up and three timed evaluations. Reference generation is outside timed evaluation.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, ctypes, json, platform, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
from .publication_experiments import save, errors, OUT
from .accuracy_geometry import TerrainModel, voxels, curved_mesh
from .accuracy_experiments import receivers
from .mapped_geometry import mapped_quality
from .polyhedron_reference import prism_sum
from .forward import gravity, magnetics
from .magnetization import demag_operator, solve_magnetization, susceptibility


def memory():
    """Read peak resident memory for the whole worker process, including imports and arrays."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (x, ctypes.c_size_t)
                for x in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
            raise OSError("Memory query failed")
        return dict(
            peak_rss_mb=c.PeakWorkingSetSize / 1e6,
            current_rss_mb=c.WorkingSetSize / 1e6,
        )
    import resource

    scale = 1e6 if sys.platform == "darwin" else 1e3
    return dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale)


def worker(case):
    """Evaluate one benchmark configuration after setup and warm-up; return timing and error records."""
    group = case["group"]
    baseline = memory()
    reference = None
    if group == "terrain":
        model = TerrainModel()
        obs = receivers(model)
        reference = model.gravity(obs)
        start = time.perf_counter()
        if case["method"] == "bodyfit":
            cells, reg = model.mesh()
            rho = model.densities[reg]
            mapped_quality(cells)
            calc = lambda: gravity(obs, cells, rho, case["order"], check=False)
            meta = dict(
                cells=len(cells),
                source_geometry_bytes=cells.nbytes + rho.nbytes,
                quadrature_points=len(cells) * case["order"] ** 3,
            )
        else:
            bounds, rho, extra = voxels(model, case["n"], case["fractions"])
            calc = lambda: prism_sum(obs, bounds, rho)
            meta = dict(
                cells=len(bounds),
                source_geometry_bytes=bounds.nbytes + rho.nbytes,
                **extra,
            )
        setup = time.perf_counter() - start
    elif group == "external":
        start = time.perf_counter()
        cells = curved_mesh(case["n"], 2)
        obs = receivers(TerrainModel(), case["nobs_axis"])
        mapped_quality(cells)
        if case["physics"] == "gravity":
            calc = lambda: gravity(obs, cells, 2000.0, 5, check=False)
        else:
            calc = lambda: magnetics(obs, cells, [32.0, -21.0, 17.0], 5, check=False)
        meta = dict(
            cells=len(cells),
            source_geometry_bytes=cells.nbytes,
            quadrature_points=len(cells) * 5**3,
        )
        setup = time.perf_counter() - start
    elif group == "demag":
        start = time.perf_counter()
        cells = curved_mesh(case["n"], 2, axes=[125, 80, 48])
        setup = time.perf_counter() - start
        chi = susceptibility([0.3, 1.2, 2.1], [20, 35, -25])
        b0 = [22500, 7500, 44017]
        mr = [12, -18, 6]

        def calc():
            d, assembly = demag_operator(cells, 8)
            m, solver = solve_magnetization(cells, chi, b0, mr, operator=d)
            return dict(M=m, assembly=assembly, solver=solver)

        meta = dict(cells=len(cells), operator_mb=9 * len(cells) ** 2 * 8 / 1e6)
        obs = np.empty((0, 3))
    else:
        raise ValueError(group)
    calc()  # Warm-up initializes reusable rules and native numeric routines.
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        got = calc()
        durations.append(time.perf_counter() - start)
    result = dict(
        **case,
        **meta,
        observations=len(obs),
        setup_seconds=setup,
        evaluation_seconds=durations,
        median_seconds=statistics.median(durations),
        min_seconds=min(durations),
        max_seconds=max(durations),
        baseline_memory=baseline,
        **memory(),
    )
    result["total_setup_plus_median_seconds"] = setup + result["median_seconds"]
    if reference is not None:
        result["errors"] = errors(got, reference)
    if group == "demag":
        result.update(last_assembly=got["assembly"], last_solver=got["solver"])
    return result


def run():
    """Launch benchmark configurations serially in isolated workers and collect the measured costs."""
    cases = [dict(group="terrain", method="bodyfit", order=q) for q in (3, 5, 7, 9, 11)]
    cases += [
        dict(group="terrain", method="voxel", n=n, fractions=4)
        for n in (12, 24, 36, 48, 64)
    ]
    cases += [dict(group="terrain", method="voxel", n=n, fractions=1) for n in (24, 36)]
    for physics in ("gravity", "magnetic"):
        cases += [
            dict(group="external", physics=physics, n=n, nobs_axis=7)
            for n in (2, 4, 6, 8)
        ]
        cases += [
            dict(group="external", physics=physics, n=4, nobs_axis=n) for n in (3, 13)
        ]
    cases += [dict(group="demag", n=n) for n in (2, 3, 4)]
    results = []
    OUT.mkdir(exist_ok=True)
    for i, case in enumerate(cases):
        filename = OUT / f"benchmark_{i:02d}.json"
        cp = subprocess.run(
            [
                sys.executable,
                "-m",
                "gravity_bodyfit.publication_benchmarks",
                "--worker",
                json.dumps(case),
                "--output",
                str(filename),
            ],
            capture_output=True,
            text=True,
        )
        if cp.returncode:
            raise RuntimeError(cp.stdout + cp.stderr)
        row = json.loads(filename.read_text())
        results.append(row)
        save("benchmarks.json", dict(complete=False, rows=results))
        print(
            "benchmark",
            i,
            case,
            "median",
            row["median_seconds"],
            "peakMB",
            row["peak_rss_mb"],
            flush=True,
        )
    budgets = []
    for target in (0.01, 0.005, 0.001):
        entry = dict(target_gradient_relative_l2=target)
        for method in ("bodyfit", "voxel"):
            allowed = [
                r
                for r in results
                if r["group"] == "terrain"
                and r["method"] == method
                and r["errors"]["gradient_E"]["relative_l2"] <= target
            ]
            best = (
                min(allowed, key=lambda x: x["total_setup_plus_median_seconds"])
                if allowed
                else None
            )
            entry[method] = best
        budgets.append(entry)
    save(
        "benchmarks.json",
        dict(
            complete=True,
            rows=results,
            error_budgets=budgets,
            environment=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                platform=platform.platform(),
                processor=platform.processor(),
            ),
            protocol="Fresh serial worker; 1 warm-up + 3 timed calls; one BLAS/OpenMP thread; same 49 terrain receivers and all gravity observables; geometry setup separate; peak RSS is whole-process high-water mark; other machine workloads not controlled. Error-budget choices are best among sampled configurations, not global optima.",
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--output")
    args = ap.parse_args()
    if args.worker:
        Path(args.output).write_text(
            json.dumps(worker(json.loads(args.worker)), indent=2, allow_nan=False),
            encoding="utf-8",
        )
    else:
        run()
