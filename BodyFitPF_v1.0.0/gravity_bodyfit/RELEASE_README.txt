# BodyFitPF v1.0.0

Integral gravity and magnetic forward modeling with hexahedra fitted to terrain
and geological interfaces. This fixed publication version supports Q1/Q2
geometry; gravity potential, vector and tensor; magnetic scalar potential,
vector and gradient; exact total-field anomaly; and prescribed or
self-consistent magnetization. Linear tensor susceptibility and fixed
remanence can be used together with self-demagnetization.

Authors: Tao Chen and Ying Rao. Code author: Tao Chen.
Publication preparation: 5 December 2026. License: MIT (LICENSE).

## Installation and reproduction

Use Python 3.12. Run commands from the directory containing gravity_bodyfit:

```sh
python -m pip install -r gravity_bodyfit/requirements_publication.txt
python -m gravity_bodyfit.reproduce_publication --mode quick
python -m gravity_bodyfit.reproduce_publication --mode figures
```

Quick mode runs 20 physical regression tests and 26 acceptance checks. Figure
mode recreates 20 main and 2 appendix figures from archived numerical arrays
in manuscript_gmd_bodyfitpf/figures_expanded. Read gravity_bodyfit/USER_MANUAL.txt
for API shapes, coordinates, units, parameter selection and limitations.

The complete campaign also needs the independent polyhedral reference:

```sh
python -m pip install -r gravity_bodyfit/requirements_reference.txt
python -m gravity_bodyfit.reproduce_publication --mode full
```

Run full mode in a separate extracted copy: it overwrites that copy's results.
Stages run serially. Each timing configuration uses a fresh worker, one
numerical-library thread, one warm-up and three timed evaluations. Elapsed
times depend on hardware and load; exact timing reproducibility is not expected.
The ordinary quick and figure commands do not require the optional reference.

## Scientific evidence

- results_forward: initial complete gravity/magnetic campaign and seven
  magnetic material scenarios. These arrays predate the generalized Q2 core.
- results_accuracy: fixed-polyhedron, smooth-boundary, mesh-parameter and
  near-face gravity checks, with analytic-prism voxel baselines.
- results_publication: independent magnetic references, Q1/Q2 coupled
  magnetization convergence, near-face controls, 27 timing configurations,
  121-receiver response profiles, 1681-receiver gravity maps and acceptance audit.

Only results_publication/benchmarks.json supplies the paper's serial performance
comparison. Its 49-receiver experiment is separate from the dense maps and
response profiles. Dense maps and profiles contain directly evaluated fields,
not interpolations of the 49 receivers. The 5 December revision improves
documentation and presentation without changing the archived numerical arrays.

SHA256SUMS.json records the exact file contents distributed with this version.
Quick checks write their test log and audit in the working copy; preserve an
untouched downloaded copy when checking the original release hashes.

## Scope and limits

The exterior API excludes active-source interiors and interfaces. Geometry
checks sample Jacobians; they do not prove global mesh validity. Constructors
cover documented benchmarks, not arbitrary geological topology. Q2 describes
geometry: density and magnetization remain constant in each cell.

The external calculation uses bounded blocks. The internal demagnetization
matrix is dense and uses 72*N^2 bytes of double-precision storage before
workspace. No large-scale demagnetization acceleration is claimed. Hysteresis,
saturation, PDE solutions and inversion are outside this release.

The earlier thesis reproduction, internal exploratory comparisons, third-party
papers and binaries are not included. Independent reference implementations
remain attributed in the source and documentation.

## Version and citation

This directory is the fixed code/data version associated with the BodyFitPF
manuscript. Future development will be distributed separately. Use GitHub's
commit permalink to retain the exact paper version; CITATION.cff gives the
software citation metadata. The companion manuscript is under author revision.

GitHub is the public distribution location. A permanent archival identifier
has not yet been assigned. A fixed GitHub commit does not itself satisfy GMD's
persistent-archive requirement; no DOI or completed journal submission is claimed.
