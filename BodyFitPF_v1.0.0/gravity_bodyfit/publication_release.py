"""Build a selective source/data archive; never copy the workspace wholesale.

Build only the reviewed forward package, synthetic data and documentation. Do not distribute the surrounding research workspace.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

from pathlib import Path
import hashlib, json, zipfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
MODULES = (
    "__init__ kernels forward forward_mesh forward_references magnetization "
    "mapped_geometry magnetic_references polyhedron_reference accuracy_geometry "
    "forward_experiments accuracy_experiments accuracy_followup accuracy_report "
    "publication_experiments publication_benchmarks publication_audit publication_figures "
    "publication_profiles publication_figures_expanded publication_dense_maps "
    "test_forward test_accuracy test_publication reproduce_publication publication_release"
).split()


def build():
    """Assemble the selected source/data release and verify its SHA-256 manifest."""
    assert json.loads((ROOT / "results_publication/audit.json").read_text())[
        "all_passed"
    ]
    files = [ROOT / (name + ".py") for name in MODULES]
    files += [
        ROOT / name
        for name in (
            "RELEASE_README.txt",
            "USER_MANUAL.txt",
            "LICENSE.txt",
            "requirements_publication.txt",
            "requirements_reference.txt",
            "CITATION.cff",
        )
    ]
    for directory in ("results_forward", "results_accuracy", "results_publication"):
        files += [
            p
            for p in (ROOT / directory).iterdir()
            if p.is_file()
            and (p.suffix in (".json", ".npz") or p.name == "physics_tests.log")
            and p.name != "manifest.json"
        ]
    entries = {
        p.relative_to(WORK).as_posix(): p.read_bytes() for p in sorted(set(files))
    }
    entries["README.txt"] = (ROOT / "RELEASE_README.txt").read_bytes()
    entries["README.md"] = (ROOT / "RELEASE_README.txt").read_bytes()
    entries["LICENSE"] = (ROOT / "LICENSE.txt").read_bytes()
    entries["CITATION.cff"] = (ROOT / "CITATION.cff").read_bytes()
    manifest = {
        name: hashlib.sha256(data).hexdigest() for name, data in entries.items()
    }
    entries["SHA256SUMS.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    target = WORK / "BodyFitPF_v1.0.0_code_data.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr("BodyFitPF_v1.0.0/" + name, data)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert (
                hashlib.sha256(archive.read("BodyFitPF_v1.0.0/" + name)).hexdigest()
                == expected
            )
    info = dict(
        archive=target.name,
        files=len(entries),
        bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        integrity_passed=True,
        redistributes_third_party_papers=False,
        redistributes_binaries=False,
    )
    (WORK / "BodyFitPF_v1.0.0_release_audit.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    build()
